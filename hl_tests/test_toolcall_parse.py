"""评分器：本地 tool_call 解析必须把 arguments 归一成「JSON 字符串表示的 dict」。

`parse_tool_call_from_text` 直接对 `data["arguments"]` 做 `json.dumps`。
若模型把参数写成 JSON 字符串（Qwen 系常见形态：`"arguments": "{\\"city\\": \\"北京\\"}"`），
就会双重编码 —— 下游 `json.loads` 拿到的是**字符串**而不是 dict，
`execute_tool` 里的 `args.get(...)` 直接 AttributeError，被判成「工具执行失败」。
这等于把一条完全合法的模型输出判错，评测结果系统性偏低。
"""
import json

import pytest

pytest.importorskip("openai")

from scripts.eval_toolcall import execute_tool, parse_tool_call_from_text

DICT_ARGS = '<tool_call>\n{"name": "get_current_weather", "arguments": {"location": "北京"}}\n</tool_call>'
STR_ARGS = '<tool_call>\n{"name": "get_current_weather", "arguments": "{\\"location\\": \\"北京\\"}"}\n</tool_call>'
NO_ARGS = '<tool_call>\n{"name": "get_current_time"}\n</tool_call>'
MULTI = DICT_ARGS + "\n" + NO_ARGS


def _args(call):
    return json.loads(call["function"]["arguments"])


def test_dict_arguments_roundtrip():
    call = parse_tool_call_from_text(DICT_ARGS)[0]
    assert _args(call) == {"location": "北京"}


def test_string_arguments_are_not_double_encoded():
    """arguments 是 JSON 字符串时，要还原成 dict 再 dumps，保证 roundtrip 仍是 dict。"""
    call = parse_tool_call_from_text(STR_ARGS)[0]
    assert _args(call) == {"location": "北京"}, f"arguments 被双重编码成 {_args(call)!r}"


def test_string_arguments_execute_ok():
    """端到端：字符串形态的参数也要能真正跑通工具，而不是回一个 error。"""
    call = parse_tool_call_from_text(STR_ARGS)[0]
    out = execute_tool({"name": call["function"]["name"], "arguments": call["function"]["arguments"]})
    assert "error" not in out, f"合法输出被判成工具失败：{out}"
    assert out["city"] == "北京"


def test_missing_arguments_default_to_empty_object():
    call = parse_tool_call_from_text(NO_ARGS)[0]
    assert _args(call) == {}


def test_multiple_calls_get_stable_ids():
    calls = parse_tool_call_from_text(MULTI)
    assert len(calls) == 2, f"两段 tool_call 应解析成 2 条，实际 {len(calls)} 条"
    assert [c["id"] for c in calls] == ["call_0", "call_1"]
    assert [c["function"]["name"] for c in calls] == ["get_current_weather", "get_current_time"]


def test_unknown_tool_reports_error_not_raises():
    """未知工具名要落成 {"error": ...} 回灌给模型，不能抛异常把整轮评测中断。"""
    out = execute_tool({"name": "no_such_tool", "arguments": "{}"})
    assert "error" in out, f"未知工具应回错误对象，实际 {out}"
    assert "no_such_tool" in out["error"], "错误信息里要带上工具名，否则模型无从纠错"

