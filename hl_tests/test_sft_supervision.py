"""回归护栏：SFT / DPO 的监督区间必须精确落在 assistant 回复上（用真实 tokenizer 验证）。

这是训练里最容易出错、又最难从 loss 曲线上看出来的一环：
监督段多算了 user 提问 → 模型学会复述问题；少了 eos → 永远停不下来；
把 pad 算进去 → 学会输出填充。这里用仓库自带的 `model/tokenizer.json`（真实 chat template）
跑一遍端到端，把「监督段 == assistant 回复 + eos」钉死。
"""
import json
import os
import random
import tempfile

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")
from transformers import AutoTokenizer

from dataset.lm_dataset import DPODataset, SFTDataset

TOKENIZER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
CONV = [{"role": "user", "content": "计算 2 加 2 等于几"},
        {"role": "assistant", "content": "答案是 4"}]
ASK = "计算 2 加 2"
REPLY = "答案是 4"


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOKENIZER_DIR)


@pytest.fixture(scope="module")
def sft_item(tok):
    d = tempfile.mkdtemp()
    path = os.path.join(d, "sft.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"conversations": CONV}, ensure_ascii=False) + "\n")
    random.seed(0)  # 关掉「随机补 system / 随机删空思考」带来的不确定性
    return SFTDataset(path, tok, max_length=512)[0]


def test_supervision_covers_reply_only(sft_item, tok):
    ids, labels = sft_item
    sup = [int(t) for t, l in zip(ids, labels) if l != -100]
    text = tok.decode(sup, skip_special_tokens=False)
    assert REPLY in text, f"监督段没覆盖回答：{text!r}"
    assert ASK not in text, f"监督段把用户提问也算进去了：{text!r}"


def test_supervision_excludes_padding(sft_item, tok):
    ids, labels = sft_item
    sup = [int(t) for t, l in zip(ids, labels) if l != -100]
    assert tok.pad_token_id not in sup, "监督段混进了 pad，模型会学着输出填充"


def test_supervision_ends_with_eos(sft_item, tok):
    """监督段必须以 <|im_end|> 收尾（其后允许紧跟一个换行 token，那是模板里的真实续接）。"""
    ids, labels = sft_item
    sup = [int(t) for t, l in zip(ids, labels) if l != -100]
    assert tok.eos_token_id in sup, "监督段没有 eos，模型学不会停止"
    tail = sup[sup.index(tok.eos_token_id) + 1:]
    assert all(t == tok("\n", add_special_tokens=False).input_ids[0] for t in tail), f"eos 之后出现了非换行 token：{tail}"


def test_dpo_mask_and_shift(tok):
    d = tempfile.mkdtemp()
    path = os.path.join(d, "dpo.jsonl")
    row = {"chosen": CONV, "rejected": [CONV[0], {"role": "assistant", "content": "不知道"}]}
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    random.seed(0)
    item = DPODataset(path, tok, max_length=256)[0]
    masked = [int(t) for t, m in zip(item["y_chosen"], item["mask_chosen"]) if m == 1]
    assert REPLY in tok.decode(masked, skip_special_tokens=False)
    assert len(item["mask_chosen"]) == len(item["y_chosen"]) == len(item["x_chosen"])
    assert torch.equal(item["x_chosen"][1:], item["y_chosen"][:-1]), "x/y 必须错开一位"
