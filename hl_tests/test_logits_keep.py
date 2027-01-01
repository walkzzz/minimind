"""评分器：logits_to_keep 这个省显存开关必须与 labels 共存。

代码注释写的是「只对最后 N 个位置算 lm_head；训练若只关心尾部可显著省显存」。
于是：
  1) 单独用 logits_to_keep=N 时，返回的 logits 必须等于全量前馈的最后 N 个位置；
  2) 同时给 labels 时不能崩，损失必须等于「尾部窗口」上的因果交叉熵。
第 2 条现在直接抛错（batch_size 6 vs 10），等于这个开关在训练态下不可用。
"""
import torch
import torch.nn.functional as F

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

VOCAB = 128
SEQ = 8


def make_model():
    torch.manual_seed(0)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=VOCAB, max_position_embeddings=128, dropout=0.0, flash_attn=False)
    model = MiniMindForCausalLM(cfg)
    model.eval()
    return model


def make_ids():
    g = torch.Generator().manual_seed(2)
    return torch.randint(0, VOCAB, (2, SEQ), generator=g)


def test_logits_to_keep_matches_full_tail():
    model = make_model()
    ids = make_ids()
    full = model(ids).logits
    tail = model(ids, logits_to_keep=4).logits
    assert full.shape == (2, SEQ, VOCAB), f"全量前馈形状变了：{tuple(full.shape)}"
    assert tail.shape == (2, 4, VOCAB)
    assert torch.allclose(tail, full[:, -4:], atol=1e-6), "logits_to_keep 截出来的尾部与全量前馈不一致"


def test_logits_to_keep_with_labels_computes_tail_loss():
    model = make_model()
    ids = make_ids()
    keep = 4
    out = model(ids, labels=ids, logits_to_keep=keep)

    # 尾部窗口 = 最后 keep 个位置的 logits；预测从窗口第 2 位开始，共 keep-1 个目标
    logits = model(ids, logits_to_keep=keep).logits
    expect = F.cross_entropy(
        logits[..., :-1, :].reshape(-1, VOCAB),
        ids[..., -(keep - 1):].reshape(-1),
        ignore_index=-100,
    )
    assert torch.allclose(out.loss, expect, atol=1e-6), "logits_to_keep + labels 的损失不是尾部窗口的交叉熵"
    # 损失必须是标量：逐样本向量会让后面的 .backward() 或日志聚合直接出错
    assert out.loss.dim() == 0, f"loss 形状应为标量，实际 {tuple(out.loss.shape)}"
