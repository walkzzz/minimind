"""评分器：PretrainDataset 的标签掩码必须按「位置」而不是按「值」判定。

现在实现是 `labels[input_ids == pad_token_id] = -100`。这个 tokenizer 的
pad_token 与 unk_token 同为 `<|endoftext|>`（id 0），所以任何被切成 id 0 的字符
（模型词表外的生僻字/emoji/乱码）都会被当成 padding 从损失里抹掉：
模型永远学不会这些字符，而日志上完全看不出异常。

契约（位置口径）：
    [0, n)        真实 token（含 BOS/EOS/unk）→ 标签等于原 token
    [n, max_len)  右填充 → 标签为 -100
"""
import json
import os
import tempfile
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("datasets")

from dataset.lm_dataset import PretrainDataset


class StubTokenizer:
    """字符级假 tokenizer：字母数字映射到 100+，其他字符（含生僻字）映射到 0，与真实 tokenizer 的 unk==pad 一致。"""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    pad_token = "<pad>"
    bos_token = "<bos>"
    eos_token = "<eos>"

    def __call__(self, text, add_special_tokens=False, max_length=None, truncation=False):
        ids = [100 + (ord(c) % 50) if (c.isalnum() or c == " ") else 0 for c in text]
        if truncation and max_length:
            ids = ids[:max_length]
        return SimpleNamespace(input_ids=ids)


TEXT = "ab cd 😀"  # 末尾 emoji 不是字母数字，会被切成 unk id 0（与 pad 同值）
MAX_LEN = 16


@pytest.fixture(scope="module")
def sample():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "pretrain.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": TEXT}, ensure_ascii=False) + "\n")
    ds = PretrainDataset(path, StubTokenizer(), max_length=MAX_LEN)
    return ds[0]


def real_len():
    """BOS + 正文（字符数）+ EOS。"""
    return 1 + len(TEXT) + 1


def test_padding_is_masked_by_position(sample):
    ids, labels = sample
    n = real_len()
    assert int((labels[n:] == -100).all()) == 1, "右填充段必须全部为 -100"
    assert int((ids[n:] == StubTokenizer.pad_token_id).all()) == 1
    assert int(ids.shape[-1]) == MAX_LEN, f"样本应按 max_length 补齐到 {MAX_LEN}，实际 {int(ids.shape[-1])}"
    assert int(labels[-1].item()) == -100, "最末位是纯填充，必须被掩掉"


def test_unk_chars_share_pad_id_so_position_matters(sample):
    """前提校验：样本里确实存在 id == pad 的真实字符（emoji）。若这条不成立，后面的泄漏用例就是空转。"""
    ids, _ = sample
    n = real_len()
    assert int((ids[:n] == StubTokenizer.pad_token_id).sum()) >= 1, "样本里没有与 pad 同值的真实字符，按值掩码的陷阱未被覆盖"



def test_real_tokens_are_supervised(sample):
    ids, labels = sample
    n = real_len()
    assert torch.equal(labels[:n], ids[:n]), "真实 token 的标签必须保留原值（unk 不能被当成 padding 抹掉）"


def test_eos_is_supervised(sample):
    _, labels = sample
    n = real_len()
    assert labels[n - 1].item() == StubTokenizer.eos_token_id
    assert labels[0].item() == StubTokenizer.bos_token_id

