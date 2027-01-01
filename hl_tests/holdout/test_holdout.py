"""holdout 验真集：全程不参与调参，只在收尾跑一次。

与主集同一类不变量，但换一批更严格的组合（逐 token 前馈、非默认 lora_alpha、
padding mask 隔离），用来抓"只在主集那几条用例上碰巧通过"的假进步。
"""
import torch
import torch.nn.functional as F

from model.model_lora import apply_lora, merge_lora, save_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

VOCAB = 128


def make_model(seed=0, **kw):
    base = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "vocab_size": VOCAB, "max_position_embeddings": 128, "dropout": 0.0, "flash_attn": False}
    base.update(kw)
    torch.manual_seed(seed)
    model = MiniMindForCausalLM(MiniMindConfig(**base))
    model.eval()
    return model


def test_holdout_incremental_prefill():
    """逐个 token 喂进去（每步都带缓存），最终 logits 必须与全量前馈一致。"""
    model = make_model()
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(0, VOCAB, (1, 6), generator=g)
    full = model(ids).logits

    past = None
    for pos in range(ids.shape[1]):
        out = model(ids[:, pos:pos + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values
        assert torch.allclose(out.logits[:, 0], full[:, pos], atol=1e-5), f"第 {pos} 步的单 token 前馈与全量前馈不一致"


def test_holdout_merge_with_custom_alpha(tmp_path):
    """lora_alpha != rank 时（scaling != 1），合并公式仍要等价。"""
    torch.manual_seed(23)
    model = make_model()
    apply_lora(model, rank=4, lora_alpha=32)
    for _, module in model.named_modules():
        if hasattr(module, "lora"):
            module.lora.B.weight.data.normal_(mean=0.0, std=0.02)

    g = torch.Generator().manual_seed(12)
    ids = torch.randint(0, VOCAB, (2, 5), generator=g)
    adapted = model(ids).logits

    lora_path = tmp_path / "lora.pth"
    merged_path = tmp_path / "merged.pth"
    save_lora(model, str(lora_path))
    merge_lora(model, str(lora_path), str(merged_path))

    plain = make_model(seed=42)
    plain.load_state_dict(torch.load(str(merged_path), map_location="cpu"), strict=False)
    plain.eval()
    assert torch.allclose(adapted, plain(ids).logits, atol=4e-2), "scaling != 1 时合并结果与旁路推理不一致"


def test_holdout_padding_mask_isolated():
    """padding 位置的 token 内容不得影响 valid 位置的 logits（mask=0 必须真的屏蔽）。"""
    model = make_model()
    g = torch.Generator().manual_seed(13)
    ids = torch.randint(0, VOCAB, (1, 6), generator=g)
    mask = torch.ones_like(ids)
    mask[:, -2:] = 0

    other = ids.clone()
    other[0, -2:] = torch.randint(0, VOCAB, (2,), generator=g)

    a = model(ids, attention_mask=mask).logits
    b = model(other, attention_mask=mask).logits
    assert torch.allclose(a[:, :-2], b[:, :-2], atol=1e-5), "被 mask 掉的 padding token 仍影响了前面的 logits"


def test_holdout_loss_backward_finite():
    """反向一次，梯度和 loss 都不能是 nan/inf（数值稳定性）。"""
    model = make_model()
    g = torch.Generator().manual_seed(14)
    ids = torch.randint(0, VOCAB, (2, 6), generator=g)
    out = model(ids, labels=ids)
    out.loss.backward()
    assert torch.isfinite(out.loss).all(), "loss 出现 nan/inf"
    total = sum(p.grad.abs().sum() for p in model.parameters() if p.grad is not None)
    assert torch.isfinite(total).all(), "梯度里出现 nan/inf"


def test_holdout_softmax_rows_sum_to_one():
    """logits 经 softmax 后每行概率和为 1，且没有整行 -inf 导致的 nan。"""
    model = make_model(flash_attn=True)
    g = torch.Generator().manual_seed(15)
    ids = torch.randint(0, VOCAB, (1, 4), generator=g)
    probs = F.softmax(model(ids).logits, dim=-1)
    assert torch.allclose(probs.sum(-1), torch.ones_like(probs.sum(-1)), atol=1e-5)
