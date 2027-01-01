"""评分器：labels 与 KV 缓存/单 token 输入同用时必须报错，不能静默给 nan。

现象：`model(ids[:, 3:4], past_key_values=cache, labels=ids[:, 3:4])` 返回 loss=nan —
因为此时 logits 只有 1 个位置，`logits[..., :-1]` 是空张量，交叉熵在空集合上求均值即 nan。
训练里一旦出现，损失会变成 nan 并污染整轮梯度，而日志上只看到一个 nan 数字，极难定位。
契约：没有可预测位置的组合应当立刻抛 ValueError。
"""
import pytest
import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

VOCAB = 128


def make_model():
    torch.manual_seed(0)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=VOCAB, max_position_embeddings=128, dropout=0.0, flash_attn=False)
    model = MiniMindForCausalLM(cfg)
    model.eval()
    return model


def test_labels_with_single_token_input_raises():
    """只有 1 个位置时没有「下一个 token」可预测，必须报错而不是回 nan。"""
    model = make_model()
    ids = torch.randint(0, VOCAB, (2, 1), generator=torch.Generator().manual_seed(1))
    with pytest.raises(ValueError) as excinfo:
        model(ids, labels=ids)
    # 报错要指向「缺少可预测位置」，而不是随便一个 ValueError 蒙过去
    assert "预测" in str(excinfo.value), f"异常消息没有指出来因：{excinfo.value}"


def test_labels_with_kv_cache_raises():
    """带 KV 缓存续训（logits 长度 1）时再传 labels，同样必须报错。"""
    model = make_model()
    ids = torch.randint(0, VOCAB, (2, 4), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        past = model(ids[:, :3], use_cache=True).past_key_values
        with pytest.raises(ValueError) as excinfo:
            model(ids[:, 3:4], past_key_values=past, use_cache=True, labels=ids[:, 3:4])
    assert "预测" in str(excinfo.value), f"异常消息没有指出来因：{excinfo.value}"


def test_normal_labels_loss_is_finite():
    """正常多位置路径不受影响：损失必须有限，且是标量（不是逐样本向量）。"""
    model = make_model()
    ids = torch.randint(0, VOCAB, (2, 5), generator=torch.Generator().manual_seed(3))
    loss = model(ids, labels=ids).loss
    assert loss is not None and torch.isfinite(loss).all()
    assert loss.dim() == 0, f"loss 应当跨 batch 求均值后返回标量，实际形状 {tuple(loss.shape)}"

