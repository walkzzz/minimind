"""评分器：`dataset/lm_dataset.py` 里「RL 侧 + 数据增强」那半边的契约（data 域）。

为什么补这块：SFT/DPO 的监督区间已经有护栏（`test_sft_supervision`），但**RL 侧三个数据集
和两个数据增强函数几乎没被跑过**（覆盖率里 `RLAIFDataset`、`AgentRLDataset` 整段 0%）。它们的错法同样安静：

    RLAIF 若不丢最后一条 → 提示里带着标准答案，模型只需抄；
    AgentRL 若不丢最后一条 → 轨迹里带着「示范回复」，agent 学到的是背答案而不是用工具；
    AgentRL 若把 system 上的 tools 字符串丢了解析 → 工具定义变成一坨转义 JSON，模型根本认不出工具；
    SFT 若不还原 tool_calls 字符串 → 模板渲染出 `\\"` 转义，训练与推理模板不一致；
    数据增强若是「总是补 system」或「总是在删空思考」→ 训练集退化成单一分布，还不报错。

钉什么：
    1. `RLAIFDataset`：只吐提示、answer 恒空、thinking 开关真的生效（用 ratio=0/1 把随机性钉死）。
    2. `AgentRLDataset`：丢最后一条、tools 字符串还原成对象（已是对象时不重复解析）、`gt` 原样透传。
    3. `SFTDataset.create_chat_prompt`：`tool_calls` 字符串还原，渲染结果里不许出现转义引号。
    4. `pre_processing_chat` / `post_processing_chat`：两条增强的边界（已有 system 不重复补、
       带 tools 的原样放行、空思考块的删/留由参数决定）。
    5. `DPODataset.__len__`：与样本行数一致（DPO 的 batch 计数错了会让学习率调度分母跟着错）。
"""
import json
import os
import random
import tempfile

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")
from transformers import AutoTokenizer

from dataset.lm_dataset import (
    AgentRLDataset,
    DPODataset,
    RLAIFDataset,
    SFTDataset,
    post_processing_chat,
    pre_processing_chat,
)

TOKENIZER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
CONV = [{"role": "user", "content": "计算 2 加 2 等于几"},
        {"role": "assistant", "content": "答案是 4"}]
REPLY = "答案是 4"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOKENIZER_DIR)


def _write_jsonl(rows) -> str:
    d = tempfile.mkdtemp()
    path = os.path.join(d, "data.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return path


# ---------------------------------------------------------------- RLAIF：只吐提示
def test_rlaif_only_yields_prompt_and_neutralises_the_answer(tok):
    """RL 的答案必须由模型现场采样：数据集若把标准答案带进提示，训练就退化成抄写。"""
    path = _write_jsonl([{"conversations": CONV}, {"conversations": CONV}])
    ds = RLAIFDataset(path, tok, max_length=256)
    assert len(ds) == 2, f"样本数不对：{len(ds)}"
    item = ds[0]
    assert set(item) == {"prompt", "answer"}, f"字段口径变了：{set(item)}"
    assert item["answer"] == "", "answer 不是空串——RL 阶段不许有标准答案"
    assert REPLY not in item["prompt"], "提示里带着标准答案，模型只需抄"
    tail = item["prompt"].split("<|im_start|>")[-1]
    assert tail.startswith("assistant"), f"最后一个回合不是 assistant：{tail[:40]!r}"
    assert "<|im_end|>" not in tail, f"生成前缀没留开口（模型会以为这轮已结束）：{tail[-40:]!r}"


@pytest.mark.parametrize("ratio", [1.0, 0.0])
def test_rlaif_thinking_ratio_really_controls_the_think_prefix(tok, ratio):
    """把概率钉成 0/1 才可判：模板对两种模式都给 <think>，差别在「开口」还是「空块已闭合」。

    - ratio=1：`<|im_start|>assistant\\n<think>\\n` —— 思考段是**打开**的，模型在里面续写推理；
    - ratio=0：`<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n` —— 空思考块**已闭合**，模型直接答。
    所以判据不能是「有没有 <think>」，只能是「尾部是不是闭合的空块」。
    """
    path = _write_jsonl([{"conversations": CONV}])
    prompt = RLAIFDataset(path, tok, max_length=256, thinking_ratio=ratio)[0]["prompt"]
    closed_empty_think = prompt.endswith("<think>\n\n</think>\n\n")
    assert closed_empty_think is (ratio == 0.0), \
        f"thinking_ratio={ratio} 时提示尾部不对：{prompt[-40:]!r}"


# ---------------------------------------------------------------- AgentRL：轨迹切片与工具还原
def _agent_rows():
    sys_msg = {"role": "system", "content": "你会用工具", "tools": json.dumps(TOOLS, ensure_ascii=False)}
    return [{"conversations": [sys_msg,
                               {"role": "user", "content": "成都天气"},
                               {"role": "assistant", "content": "示范回复，必须被丢掉"}],
             "gt": {"city": "成都", "expect": ["晴", "多云"]}}]


def test_agent_rl_drops_the_demo_reply_and_restores_tools(tok):
    """最后一条是「示范回复」，必须丢掉；system 上的 tools 是 JSON 字符串，必须还原成对象。"""
    ds = AgentRLDataset(_write_jsonl(_agent_rows()), tok, max_length=256)
    assert len(ds) == 1
    item = ds[0]
    assert set(item) == {"messages", "tools", "gt"}, f"字段口径变了：{set(item)}"
    assert len(item["messages"]) == 2, f"没丢掉示范回复，还留着 {len(item['messages'])} 条"
    assert all(m["content"] != "示范回复，必须被丢掉" for m in item["messages"])
    assert item["tools"] == TOOLS, f"tools 没被还原成对象：{item['tools']!r}"


def test_agent_rl_keeps_gt_untouched_and_tolerates_object_tools(tok):
    """`gt` 是奖励函数的判据，必须原样透传；tools 已经是对象时不许再 json.loads（会抛 TypeError）。"""
    rows = _agent_rows()
    rows[0]["conversations"][0]["tools"] = TOOLS          # 直接给对象，不给字符串
    ds = AgentRLDataset(_write_jsonl(rows), tok, max_length=256)
    item = ds[0]
    assert item["tools"] == TOOLS, "对象形态的 tools 被改坏了"
    assert item["gt"] == {"city": "成都", "expect": ["晴", "多云"]}, "gt 被改写了"


def test_agent_rl_without_tools_yields_none(tok):
    """没有工具定义的样本 tools 必须是 None（不是空列表、不是 "null" 字符串）。"""
    rows = [{"conversations": [{"role": "user", "content": "随便聊聊"},
                               {"role": "assistant", "content": "示范"}],
             "gt": "ok"}]
    item = AgentRLDataset(_write_jsonl(rows), tok, max_length=128)[0]
    assert item["tools"] is None, f"无工具时 tools 应为 None，实际 {item['tools']!r}"
    assert len(item["messages"]) == 1


# ---------------------------------------------------------------- SFT：tool_calls 还原
def test_sft_restores_tool_calls_json_instead_of_escaping_it(tok):
    """`tool_calls` 在 jsonl 里常是字符串；不还原就会渲染成一坨转义 JSON，训练与推理模板不一致。"""
    calls = [{"id": "call_1", "type": "function",
              "function": {"name": "get_weather", "arguments": "{\"city\": \"成都\"}"}}]
    conv = [{"role": "system", "content": "你会用工具", "tools": json.dumps(TOOLS, ensure_ascii=False)},
            {"role": "user", "content": "成都天气"},
            {"role": "assistant", "content": "", "tool_calls": json.dumps(calls, ensure_ascii=False)}]
    ds = SFTDataset(_write_jsonl([{"conversations": conv}]), tok, max_length=512)
    assert len(ds) == 1, f"SFT 样本数不对：{len(ds)}"
    prompt = ds.create_chat_prompt(ds.samples[0]["conversations"])
    assert "get_weather" in prompt, "工具名没被渲染出来"
    assert '\\"' not in prompt, f"tool_calls 没还原，渲染出转义引号：{prompt[:200]!r}"


# ---------------------------------------------------------------- 数据增强的两个函数
def test_pre_processing_does_not_add_a_second_system(monkeypatch):
    """首条已经是 system 时不许再补一条（两个 system 会让模板报错或语义错乱）。"""
    monkeypatch.setattr(random, "random", lambda: 0.0)     # 强制「会补 system」的分支
    conv = [{"role": "system", "content": "原有系统提示"}, {"role": "user", "content": "你好"}]
    out = pre_processing_chat(conv)
    assert len(out) == 2 and out[0]["content"] == "原有系统提示", f"被补了第二条 system：{out}"


def test_pre_processing_passes_through_tool_conversations(monkeypatch):
    """带工具定义的对话必须原样放行：补 system 或裁剪都会破坏工具描述。"""
    monkeypatch.setattr(random, "random", lambda: 0.0)
    conv = [{"role": "user", "content": "天气"},
            {"role": "assistant", "content": "查一下", "tools": "[]"}]
    out = pre_processing_chat(conv)
    assert out == conv, "带 tools 的对话被改动了"


@pytest.mark.parametrize("flag,expect_removed", [(True, True), (False, False)])
def test_post_processing_empty_think_is_explicitly_controllable(flag, expect_removed):
    """`remove_empty_think` 显式给值时不许再掷骰子——DPO 靠它保证 chosen/rejected 只差在回答内容。"""
    text = "<think>\n\n</think>\n\n你好"
    out = post_processing_chat(text, remove_empty_think=flag)
    assert ("<think>" not in out) is expect_removed, f"flag={flag} 时没按指定行事：{out!r}"


def test_post_processing_keeps_text_without_empty_think_unchanged():
    """没有空思考块时函数不该动任何字节（否则会把正常内容里的空行也吃掉）。"""
    text = "<think>\n推理过程\n</think>\n\n答案"
    assert post_processing_chat(text, remove_empty_think=True) == text


# ---------------------------------------------------------------- DPO 的样本数
def test_dpo_len_matches_rows(tok):
    """DPO 的 `__len__` 错了会让 batch/学习率分母一起错，而且只在跑起来之后才看得出来。"""
    rows = [{"chosen": CONV, "rejected": [{"role": "user", "content": "计算 2 加 2 等于几"},
                                          {"role": "assistant", "content": "等于 5"}]},
            {"chosen": CONV, "rejected": CONV}]
    ds = DPODataset(_write_jsonl(rows), tok, max_length=256)
    assert len(ds) == 2, f"DPO 样本数不对：{len(ds)}"
    assert ds.max_length == 256
