"""`scripts/chat_api.py` 的入口契约：把「命令行聊天客户端」当被测对象，而不是真连 LLM。

这个脚本是仓库里 `scripts/*` 四个 0% 覆盖的入口之一，形状还特别别扭：
**没有 `if __name__ == "__main__"`，整个文件就是一个模块级 `while True`**，一 import 就开始等输入。
所以测它只能用「真跑入口 + 只替换外部依赖」的老办法（与 `train_lora` / `train_pretrain` 同一套 harness），
外部依赖只打桩两处——`openai.OpenAI`（网络客户端）与 `builtins.input`（终端输入）。

跑法说明：用 `exec(compile(源码, 脚本路径, "exec"), 自备命名空间)` 而不是 `runpy.run_path`。
源码一字不改、`__name__` 仍是 `__main__`，差别只在命名空间是我给的——这样脚本因为 `while True` 没有 break、
以 `EOFError` 穿出时，我们还能拿到它的 `conversation_history` 去做断言（run_path 的命名空间拿不到）。
coverage 依旧按 `scripts/chat_api.py` 的路径记账，不因为换了载入方式而偏袒。

不测什么（如实写在这里，别假装测了）：
    - 不测真实服务端行为（本仓库不起 HTTP 服务），也不测 OpenAI SDK 本身；
    - `stream = False` 那条分支**这轮盖不到**：脚本把 `stream` 写死成 True，不为了覆盖去改被测源码，
      所以它在覆盖率报告里会留下 `41-44`；
    - 文件末尾的 `print('\\n\\n')`（第 67 行）也盖不到：`while True` 没有 break，
      唯一的退出方式是 `input` 抛 `EOFError`，异常直接穿出脚本——这条也如实记账。
"""
import builtins
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = ROOT / "scripts/chat_api.py"


def chunk(delta=..., with_choices=True):
    """造一个流式分片。with_choices=False 表示「只带 usage 的尾包」，delta=None 表示 delta 缺失。"""
    if not with_choices:
        return SimpleNamespace(choices=[])
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def body(text):
    return SimpleNamespace(reasoning_content=None, content=text)


def think(text):
    return SimpleNamespace(reasoning_content=text, content=None)


class FakeClient:
    """替身客户端：记下每次请求，按顺序返回预先排好的分片序列。"""

    calls: ClassVar[list] = []
    responses: ClassVar[list] = []
    init_kwargs: ClassVar[dict] = {}
    prompts: ClassVar[list] = []

    def __init__(self, **kwargs):
        type(self).init_kwargs = dict(kwargs)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        type(self).calls.append(kwargs)
        return type(self).responses.pop(0) if type(self).responses else []


@pytest.fixture()
def run_chat(monkeypatch):
    """真跑一遍脚本：input 按顺序喂问题，喂完抛 EOFError 收场（脚本事實上的唯一退出路径）。"""

    def _run(inputs, responses):
        FakeClient.calls = []
        FakeClient.responses = [list(r) for r in responses]
        FakeClient.init_kwargs = {}
        FakeClient.prompts = []
        remaining = list(inputs)

        def fake_input(prompt=""):
            FakeClient.prompts.append(prompt)
            if not remaining:
                raise EOFError("输入喂完了")
            return remaining.pop(0)

        monkeypatch.setattr(builtins, "input", fake_input)
        monkeypatch.setattr("openai.OpenAI", FakeClient)
        namespace = {"__name__": "__main__", "__file__": str(SCRIPT)}
        out = io.StringIO()
        error = None
        with contextlib.redirect_stdout(out):
            try:
                exec(compile(SCRIPT.read_text(encoding="utf-8"), str(SCRIPT), "exec"), namespace)  # noqa: S102 —— 被测对象就是模块级脚本，除了 exec/runpy 没有别的载入口
            except EOFError as exc:  # 脚本没有 break，EOFError 就是它的正常退出
                error = exc
        return out.getvalue(), error, namespace

    return _run


def test_stream_prints_thinking_grey_and_body_plain(run_chat):
    """流式路径：思考段落套灰色转义、正文原样拼出，且**只有正文进历史**。"""
    responses = [[
        chunk(with_choices=False),   # 只带 usage 的尾包 → 必须跳过
        chunk(delta=None),           # delta 缺失 → 必须跳过
        chunk(delta=think("先想一下")),
        chunk(delta=body("答")),
        chunk(delta=body("案")),
    ]]
    out, error, _ns = run_chat(["你好"], responses)

    assert error is not None, "脚本应当以 EOFError 退出（它没有 break）"
    assert FakeClient.prompts == ["[Q]: ", "[Q]: "], "提问提示符应由 input 的 prompt 参数给出"
    assert "[A]: " in out, "回答提示符缺失"
    assert "\033[90m先想一下\033[0m" in out, "思考内容必须用灰色包起来"
    assert "答案" in out, "正文分片要按顺序拼出来"
    assert "\033[90m先想一下\033[0m答案" in out, "思考必须在正文之前，且思考不重复"
    assert FakeClient.calls[0]["messages"] == [{"role": "user", "content": "你好"}]


def test_thinking_never_enters_history(run_chat):
    """两轮之后历史是 [Q1, A1, Q2, A2]，A 里只有正文，思考段落不许进上下文（否则历史膨胀）。"""
    responses = [[chunk(delta=think("想"))], [chunk(delta=body("一"))]]
    _, _, ns = run_chat(["问一", "问二"], responses)

    history = ns["conversation_history"]
    assert history[0] == {"role": "user", "content": "问一"}
    assert history[1] == {"role": "assistant", "content": ""}, "第一轮只有思考时，正文是空串"
    assert history[2] == {"role": "user", "content": "问二"}
    assert history[3] == {"role": "assistant", "content": "一"}
    assert all("想" not in m["content"] for m in history), f"思考内容混进历史了：{history}"


def test_history_window_slices_recent_messages(run_chat):
    """`history_messages_num = 0` 时，每次请求只带「当前这一个问题」（-1 是因为问题已追加进历史）。"""
    responses = [[chunk(delta=body("一"))], [chunk(delta=body("二"))]]
    run_chat(["问一", "问二"], responses)

    assert len(FakeClient.calls) == 2, "第二轮必须再发一次请求"
    first, second = FakeClient.calls
    assert first["messages"] == [{"role": "user", "content": "问一"}]
    assert second["messages"] == [{"role": "user", "content": "问二"}], \
        f"历史窗口切片不对：{second['messages']}"


def test_request_parameters_are_the_documented_ones(run_chat):
    """请求参数是契约：model / stream / temperature / max_tokens / top_p / 思考开关都写死在这里。"""
    run_chat(["hi"], [[chunk(delta=body("ok"))]])
    sent = FakeClient.calls[0]
    assert sent["model"] == "minimind-local:latest"
    assert sent["stream"] is True
    assert sent["temperature"] == 0.8
    assert sent["max_tokens"] == 2048
    assert sent["top_p"] == 0.8
    assert sent["extra_body"]["chat_template_kwargs"]["open_thinking"] is True
    assert sent["extra_body"]["reasoning_effort"] == "medium"


def test_client_points_at_local_service_with_placeholder_key(run_chat):
    """客户端初始化：base_url 指向本地服务，api_key 只是占位（本地服务不校验）。"""
    run_chat(["x"], [[chunk(delta=body("y"))]])
    assert FakeClient.init_kwargs["base_url"] == "http://localhost:11434/v1"
    assert FakeClient.init_kwargs["api_key"] == "sk-123"


def test_empty_stream_leaves_no_leftover_state(run_chat):
    """一个分片都没有（服务端被过滤）：不许崩，第二轮照样能发请求且历史仍是完整问答对。"""
    out, _, ns = run_chat(["q1", "q2"], [[], [chunk(delta=body("r2"))]])
    assert "[A]: " in out
    history = ns["conversation_history"]
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    assert history[1]["content"] == "" and history[3]["content"] == "r2"
