"""契约/集成层：把「真实 tokenizer + 真实 Dataset + 真实模型」串起来跑，验证能拼装。

为什么需要这一层：单元用例钉的是单个零件的契约（形状、异常、掩码、编码），
58 条全绿也只证明「零件没坏」。真正会出问题的地方在**拼装处**——
dataset 补出来的 pad 与 labels 的 -100 对不对齐、batch 拼起来 dtype 对不对、
损失能不能反向、优化器接上去是不是真的在降损、生成循环吐出来的 id 在不在词表内。
这些事只有把真件接起来跑才看得见。

四条约定的边界：CPU 秒级、固定种子、不下载任何东西（tokenizer 用仓库自带的 `model/tokenizer.json`）。
"""
import json
import os
import tempfile

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")
from transformers import AutoTokenizer

from dataset.lm_dataset import PretrainDataset, SFTDataset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

TOKENIZER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "model")
MAX_LEN = 64


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOKENIZER_DIR)


def make_model(vocab_size):
    """与训练同构的小模型：只缩尺寸，不改结构（flash_attn 关掉以便 CPU 跑）。"""
    torch.manual_seed(0)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=vocab_size, max_position_embeddings=256, dropout=0.0, flash_attn=False)
    return MiniMindForCausalLM(cfg)


@pytest.fixture(scope="module")
def pretrain_batch(tok):
    """两条长短不一的语料 → PretrainDataset 各自补齐到 MAX_LEN → 拼成 batch。"""
    d = tempfile.mkdtemp()
    path = os.path.join(d, "pretrain.jsonl")
    rows = [{"text": "小猫坐在窗台上看雨。"}, {"text": "1+1=2"}]
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    ds = PretrainDataset(path, tok, max_length=MAX_LEN)
    ids = torch.stack([ds[i][0] for i in range(len(ds))])
    labels = torch.stack([ds[i][1] for i in range(len(ds))])
    return ids, labels


def test_pretrain_batch_shapes_and_padding(tok, pretrain_batch):
    """拼装契约：batch 里两条样本同长（补齐生效），且短的那条确实带 -100 填充。"""
    ids, labels = pretrain_batch
    assert ids.shape == labels.shape == (2, MAX_LEN), f"batch 形状 {tuple(ids.shape)} / {tuple(labels.shape)}"
    assert ids.dtype == torch.long, f"input_ids 必须是 long，实际 {ids.dtype}"
    assert int((labels == -100).sum()) > 0, "两条长度不同的语料拼起来却没有填充位：补齐或掩码有一处没生效"
    assert int(ids.max()) < len(tok), "出现了词表外的 token id"


def test_pretrain_batch_backward_is_finite(tok, pretrain_batch):
    """拼装契约：dataset 产出的批能喂进模型、损失有限、反向给出有限梯度。"""
    ids, labels = pretrain_batch
    model = make_model(len(tok))
    model.train()
    out = model(ids, labels=labels)
    assert out.loss is not None and torch.isfinite(out.loss).all(), "真实数据批的损失不是有限值"
    assert out.loss.dim() == 0
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "反向没有落任何梯度"
    assert all(torch.isfinite(g).all() for g in grads), "梯度里出现了 nan/inf"


def test_one_batch_overfit_reduces_loss(tok, pretrain_batch):
    """拼装契约：optimizer + loss + backward 三者接对了，同一批反复训应当降损。"""
    ids, labels = pretrain_batch
    model = make_model(len(tok))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    first = last = None
    for _ in range(25):
        out = model(ids, labels=labels)
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        last = float(out.loss)
        if first is None:
            first = last
    assert last < first * 0.9, f"25 步后损失几乎没动：{first:.4f} -> {last:.4f}（优化器或梯度链路接错了）"


def test_sft_sample_trains_one_step(tok):
    """SFT 侧的同一条拼装路径：chat 模板渲染 → 分词 → 模型 → 有限损失。"""
    d = tempfile.mkdtemp()
    path = os.path.join(d, "sft.jsonl")
    conv = [{"role": "user", "content": "计算 2 加 2 等于几"}, {"role": "assistant", "content": "答案是 4"}]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"conversations": conv}, ensure_ascii=False) + "\n")
    ds = SFTDataset(path, tok, max_length=MAX_LEN)
    ids, labels = ds[0]
    assert ids.shape == labels.shape, "SFT 的 ids / labels 必须同长"
    assert int((labels != -100).sum()) > 0, "监督段为空：整条样本对损失没有贡献"
    model = make_model(len(tok))
    out = model(ids.unsqueeze(0), labels=labels.unsqueeze(0))
    assert out.loss is not None and torch.isfinite(out.loss).all()


def test_generate_stays_in_vocab(tok):
    """生成循环的拼装契约：贪心解码的 token id 必须落在词表内，且不覆盖输入前缀。"""
    model = make_model(len(tok))
    model.eval()
    prompt = torch.tensor([[tok.bos_token_id, 100, 101, 102]], dtype=torch.long)
    got = model.generate(inputs=prompt, max_new_tokens=6, do_sample=False, eos_token_id=tok.eos_token_id)
    assert got.shape[0] == 1 and got.shape[1] >= prompt.shape[1], f"生成结果形状异常：{tuple(got.shape)}"
    assert torch.equal(got[:, : prompt.shape[1]], prompt), "生成把输入前缀改掉了"
    assert int(got.max()) < len(tok), "生成了词表外的 id（embedding 会越界）"
