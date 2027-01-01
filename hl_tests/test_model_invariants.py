"""hl-loop 主评分器：MiniMind 模型的数值/形状不变量（秒级，CPU，小配置）。

这些用例不是"跑一遍看看"，每条都写死一个可证伪的不变量：
- 因果性：改后面的 token，前面位置的 logits 不允许变；
- KV 缓存一致性：带缓存分块前馈 == 一次性全量前馈；
- LoRA 零初始化无损、合并公式等价；
- 损失对齐（左移一位）与 -100 忽略；
- MoE 辅助损失非负、系数为 0 时恒 0；
- RMSNorm 手算对照。

评分器契约见仓库根 hl.config.json；改这里的期望值等于改评分器，属于自欺。
"""
import pytest
import torch
import torch.nn.functional as F

from model.model_lora import apply_lora, merge_lora, save_lora
from model.model_minimind import (
    MiniMindConfig,
    MiniMindForCausalLM,
    RMSNorm,
    apply_rotary_pos_emb,
    precompute_freqs_cis,
)

VOCAB = 128
SEQ = 8


def make_config(**kw):
    """统一的小配置：2 层、64 维、4 Q 头 / 2 KV 头，CPU 上单次前向毫秒级。"""
    base = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "vocab_size": VOCAB, "max_position_embeddings": 128, "dropout": 0.0, "flash_attn": False}
    base.update(kw)
    return MiniMindConfig(**base)


def make_model(seed=0, **kw):
    """固定种子建模型并切到 eval，避免 dropout 让两次前向不可比。"""
    torch.manual_seed(seed)
    model = MiniMindForCausalLM(make_config(**kw))
    model.eval()
    return model


def make_ids(seed=1, batch=2, seq=SEQ):
    """生成合法范围内的随机 token 序列。"""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (batch, seq), generator=g)


# ---------- 1. 形状与数值健康 ----------
@pytest.mark.parametrize("flash", [False, True])
def test_logits_shape_and_finite(flash):
    model = make_model(flash_attn=flash)
    ids = make_ids()
    out = model(ids)
    assert out.logits.shape == (2, SEQ, VOCAB)
    assert torch.isfinite(out.logits).all(), "logits 里出现 nan/inf"


# ---------- 2. 因果性：未来 token 不得影响过去位置 ----------
@pytest.mark.parametrize("flash", [False, True])
def test_causality_no_future_leak(flash):
    model = make_model(flash_attn=flash)
    ids = make_ids()
    tampered = ids.clone()
    tampered[0, 5] = (int(ids[0, 5]) + 7) % VOCAB

    a = model(ids).logits
    b = model(tampered).logits
    # 位置 0..4 只看得到 token 0..4，必须逐位相同
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6), "改位置 5 的 token 却影响了位置 <5 的 logits"
    # 位置 5 之后必须确实受影响（否则说明扰动根本没进模型，是假通过）
    assert not torch.allclose(a[:, 5:], b[:, 5:], atol=1e-6), "扰动没有生效，这条用例是空跑"


# ---------- 3. KV 缓存一致性：分块前馈 == 全量前馈 ----------
@pytest.mark.parametrize("flash", [False, True])
@pytest.mark.parametrize("split", [1, 3, 5])
def test_kv_cache_chunk_equals_full(flash, split):
    model = make_model(flash_attn=flash)
    ids = make_ids()
    full = model(ids).logits

    first = model(ids[:, :split], use_cache=True)
    past = first.past_key_values
    rest = model(ids[:, split:], past_key_values=past, use_cache=True)

    assert torch.allclose(first.logits, full[:, :split], atol=1e-5), "前半段 logits 与全量前馈不一致"
    assert torch.allclose(rest.logits, full[:, split:], atol=1e-5), (
        f"带 KV 缓存从第 {split} 个 token 续算的 logits 与全量前馈不一致：causal mask 没有对齐绝对位置")


# ---------- 4. LoRA：零初始化无损 + 合并等价 ----------
def test_lora_zero_init_is_lossless():
    model = make_model()
    ids = make_ids()
    base = model(ids).logits
    apply_lora(model, rank=4)
    after = model(ids).logits
    assert torch.allclose(base, after, atol=1e-6), "B 全零时挂上 LoRA 竟改变了输出"


def test_lora_merge_equals_adapter(tmp_path):
    torch.manual_seed(7)
    model = make_model()
    apply_lora(model, rank=4)
    # 把 B 打散成非零，模拟训练后的旁路
    for _, module in model.named_modules():
        if hasattr(module, "lora"):
            module.lora.B.weight.data.normal_(mean=0.0, std=0.05)

    ids = make_ids(seed=3)
    adapted = model(ids).logits

    lora_path = tmp_path / "lora.pth"
    merged_path = tmp_path / "merged.pth"
    save_lora(model, str(lora_path))
    merge_lora(model, str(lora_path), str(merged_path))

    plain = make_model(seed=99)  # 只用来提供同结构的容器，权重稍后覆盖
    state = torch.load(str(merged_path), map_location="cpu")
    plain.load_state_dict(state, strict=False)
    plain.eval()
    merged = plain(ids).logits

    # 合并结果以 half 落盘，容差按 half 精度给
    assert torch.allclose(adapted, merged, atol=2e-2), "merge_lora 得到的权重与「原权重 + 旁路」推理结果不一致"


# ---------- 5. 损失：左移一位 + 忽略 -100 ----------
def test_loss_matches_manual_shift():
    model = make_model()
    ids = make_ids()
    labels = ids.clone()
    labels[:, -2:] = -100

    out = model(ids, labels=labels)
    manual = F.cross_entropy(
        out.logits[..., :-1, :].reshape(-1, VOCAB),
        labels[..., 1:].reshape(-1),
        ignore_index=-100,
    )
    assert torch.allclose(out.loss, manual, atol=1e-6), "loss 与手算的左移交叉熵不一致"


# ---------- 6. MoE：辅助损失非负、系数为 0 时恒 0 ----------
@pytest.mark.parametrize("coef", [0.0, 5e-4])
def test_moe_aux_loss(coef):
    model = make_model(use_moe=True, num_experts=4, num_experts_per_tok=1, router_aux_loss_coef=coef)
    ids = make_ids()
    model.train()
    out = model(ids)
    assert torch.isfinite(out.logits).all()
    assert float(out.aux_loss) >= 0.0, "MoE 辅助损失出现了负值"
    if coef == 0.0:
        assert float(out.aux_loss) == 0.0, "router_aux_loss_coef=0 时辅助损失应为 0"


# ---------- 7. RMSNorm 手算对照 ----------
def test_rmsnorm_matches_formula():
    torch.manual_seed(0)
    norm = RMSNorm(16, eps=1e-6)
    x = torch.randn(3, 5, 16)
    expect = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)) * norm.weight
    assert torch.allclose(norm(x), expect, atol=1e-6)


# ---------- 8. RoPE：旋转保范数、cos²+sin²=1 ----------
def test_rope_rotates_without_changing_norm():
    cos, sin = precompute_freqs_cis(dim=16, end=32, rope_base=1e6)
    assert torch.allclose(cos.pow(2) + sin.pow(2), torch.ones_like(cos), atol=1e-5), "cos²+sin² 不等于 1"
    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    cos_t, sin_t = cos[:8].unsqueeze(0), sin[:8].unsqueeze(0)
    q2, k2 = apply_rotary_pos_emb(q, k, cos_t, sin_t)
    assert torch.allclose(q2.norm(dim=-1), q.norm(dim=-1), atol=1e-5), "RoPE 改变了向量范数"
    assert torch.allclose(k2.norm(dim=-1), k.norm(dim=-1), atol=1e-5)


# ---------- 9. 贪心生成：有无缓存、输出长度都要一致 ----------
def test_greedy_generate_cache_consistency():
    model = make_model()
    ids = make_ids(seed=5, batch=1, seq=4)
    with_cache = model.generate(ids, max_new_tokens=4, do_sample=False, eos_token_id=None, use_cache=True)
    no_cache = model.generate(ids, max_new_tokens=4, do_sample=False, eos_token_id=None, use_cache=False)
    assert with_cache.shape == (1, 4 + 4)
    assert torch.equal(with_cache, no_cache), "use_cache=True/False 的贪心生成结果不一致"
