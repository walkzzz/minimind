"""分词器训练脚本（`trainer/train_tokenizer.py`）的契约：词表不可逆、特殊 token 被吞掉，都不会报错。

这个脚本只在 `__main__` 里被调用，所以此前覆盖率是 0%。它的失败方式全是「安静地做错」：

    1. **格式认错就吐出空词表**。`get_texts` 早先只解析 `conversations`，把 `DATA_PATH` 指向预训练
       语料（`{"text": ...}`）时一条文本都取不到，BPE 只靠 `initial_alphabet` 训练，产出没有一条 merge
       的词表，全程不报错。现在取不到必须 `ValueError`——这条用例钉的就是「不许安静地空转」。
    2. **工具/思考 token 不能被当成 special**。`skip_special_tokens=True` 会把这些标记一起吞掉，
       于是回复里的 `<tool_call>` 在解码后凭空消失。所以结构类 token（`<|im_start|>` 等）标 special，
       工具类（`<tool_call>`/`<think>`）与 buffer 标非 special——这一条只能靠「解码后还在不在」来验。
    3. **特殊 token 必须单个 token**。若被 BPE 拆成几个字节片段，`token_to_id` 照样能查到 id，
       但编码 `<|im_end|>` 会变成好几段，模板对齐全靠它，一拆就废。
    4. **ByteLevel 必须可逆**：encode→decode 要逐字回到原文，否则中文乱码而训练照跑。

另外钉两条结构性事实：buffer 预留数量恰好补齐到 `SPECIAL_TOKENS_NUM`；`tokenizer_config.json` 的
bos/eos/pad 指向正确、`chat_template` 能渲染出带 `<think>` 的结构。
"""
import json

import pytest

pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from transformers import AutoTokenizer

from trainer import train_tokenizer as T

VOCAB = 800            # 语料小，训练到 800 就够；真实脚本用 6400
STRUCT_SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
TOOL_TOKENS = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"]


def write_corpus(path, n=12, bad_lines=True, blank=True, only_unusable=False):
    """写一份混合语料：预训练格式 + SFT 格式，中间掺坏行与空白行。"""
    lines = []
    if only_unusable:
        # 只有无关字段：两种格式都对不上，应当一条文本都取不到
        lines = [json.dumps({"foo": i}) for i in range(4)]
    else:
        for _ in range(n):
            lines.append(json.dumps({"text": "人工智能是计算机科学的一个分支，它企图了解智能的实质。" * 3}))
            lines.append(json.dumps({"conversations": [
                {"role": "user", "content": "你来自哪里？"},
                {"role": "assistant", "content": "我来自月球。"},
            ]}))
    if bad_lines and not only_unusable:
        lines.insert(3, "{这行坏了")                     # JSON 解不开
    if blank and not only_unusable:
        lines.insert(5, json.dumps({"text": "   "}))      # 空白文本没有 BPE 贡献
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """整模块只训一次词表：训练本身是主要耗时项，7 条用例共用同一份产物。"""
    d = tmp_path_factory.mktemp("tok")
    corpus = write_corpus(d / "corpus.jsonl")
    out = d / "out"
    T.train_tokenizer(str(corpus), str(out), VOCAB)
    return out


# ---------------------------------------------------------------- 1. 语料读取
def test_get_texts_reads_both_formats_and_skips_junk(tmp_path):
    """`{"text": ...}` 与 `{"conversations": [...]}` 都要吃到；坏行与空白行跳过而不是让训练崩。"""
    corpus = write_corpus(tmp_path / "c.jsonl", n=5)
    got = list(T.get_texts(str(corpus)))
    assert len(got) == 10, f"5 条预训练 + 5 条 SFT 应得 10 条文本，实际 {len(got)} 条"
    assert any("人工智能" in t for t in got), "预训练格式（text 字段）的文本没被读出来"
    assert any("你来自哪里" in t for t in got), "SFT 格式的 conversations 没被拼出来"
    assert all(t.strip() for t in got), "空白文本没有被过滤，会让 BPE 的计数虚高"


def test_get_texts_raises_instead_of_producing_an_empty_vocab(tmp_path):
    """取不到任何文本时必须 ValueError——历史上这里的静默空转产出了没有 merge 的废词表。"""
    corpus = write_corpus(tmp_path / "bad.jsonl", only_unusable=True)
    with pytest.raises(ValueError) as exc:
        list(T.get_texts(str(corpus)))
    assert "text" in str(exc.value) and "conversations" in str(exc.value), \
        f"报错信息应指出两种合法格式，实际：{exc.value}"


# ---------------------------------------------------------------- 2. 词表规模与特殊 token
def test_every_special_token_has_one_slot_and_buffers_fill_to_the_quota(trained):
    """36 个特殊 token 必须一人一个 id（0..35），buffer 恰好补齐到 `SPECIAL_TOKENS_NUM`。

    注意 `<|endoftext|>` 同时是 pad 与 unk（id 0），所以这里不能用「不等于 unk」当存在性判据——
    正确的判据是「逐个 id 唯一且整块连续占据 0..35」。
    """
    tk = AutoTokenizer.from_pretrained(trained)
    cfg = json.loads((trained / "tokenizer_config.json").read_text(encoding="utf-8"))
    decoder = cfg["added_tokens_decoder"]
    assert sorted(int(k) for k in decoder) == list(range(T.SPECIAL_TOKENS_NUM)), \
        f"特殊 token 的 id 不是 0..{T.SPECIAL_TOKENS_NUM - 1} 连续整块，实际 {sorted(int(k) for k in decoder)}"
    contents = [v["content"] for v in decoder.values()]
    assert len(set(contents)) == len(contents) == T.SPECIAL_TOKENS_NUM, "特殊 token 内容重复或有缺"
    for name in STRUCT_SPECIALS + TOOL_TOKENS:
        assert name in contents, f"{name} 不在特殊 token 表里"
    n_buffer = T.SPECIAL_TOKENS_NUM - (21 + 6)   # 结构类 21 个 + 工具类 6 个
    assert n_buffer == 9, f"SPECIAL_TOKENS_NUM={T.SPECIAL_TOKENS_NUM} 与固定 token 数不匹配"
    for i in range(1, n_buffer + 1):
        assert f"<|buffer{i}|>" in contents, f"预留位没补齐：缺 <|buffer{i}|>"
    assert "<|buffer" + str(n_buffer + 1) + "|>" not in contents, "多出一个 buffer token，超出预留额度"
    assert len(tk) <= VOCAB, f"词表长度 {len(tk)} 超过了请求的 {VOCAB}"


def test_config_marks_structure_tokens_special_and_tool_tokens_not(trained):
    """`special` 标记必须按类分流：结构类 True、工具类与 buffer False（否则解码会吞掉工具标记）。"""
    cfg = json.loads((trained / "tokenizer_config.json").read_text(encoding="utf-8"))
    by_content = {v["content"]: v["special"] for v in cfg["added_tokens_decoder"].values()}
    for name in STRUCT_SPECIALS:
        assert by_content[name] is True, f"{name} 是结构 token，必须标 special=True"
    for name in TOOL_TOKENS + ["<|buffer1|>", "<|buffer9|>"]:
        assert by_content[name] is False, f"{name} 标成了 special，解码时会被 skip_special_tokens 吞掉"


# ---------------------------------------------------------------- 3. 解码时谁能活下来
def test_tool_tokens_survive_skip_special_but_structure_tokens_do_not(trained):
    """`skip_special_tokens=True` 必须只吞结构 token；工具/思考 token 要留在解码结果里。"""
    tk = AutoTokenizer.from_pretrained(trained)
    text = "<tool_call>{\"name\": \"x\"}</tool_call><|im_end|>"
    out = tk.decode(tk.encode(text), skip_special_tokens=True)
    assert "<tool_call>" in out and "</tool_call>" in out, \
        f"工具标记被 skip_special_tokens 吞掉了，回复里的调用痕迹会消失：{out!r}"
    assert "<|im_end|>" not in out, f"结构 token 没被跳掉，说明 special 标记整体失效：{out!r}"
    # 思考 token 同理：它必须能被解码出来，否则前端拿不到思考段
    think = tk.decode(tk.encode("<think>思考</think>"), skip_special_tokens=True)
    assert "<think>" in think and "</think>" in think, f"思考标记被吞了：{think!r}"


# ---------------------------------------------------------------- 4. 不可拆 + 可逆
def test_special_tokens_are_never_split_and_bytelevel_is_lossless(trained):
    """特殊 token 必须编成单个 id；任意文本 encode→decode 必须逐字回到原文。"""
    tk = AutoTokenizer.from_pretrained(trained)
    for name in STRUCT_SPECIALS + TOOL_TOKENS:
        enc = tk.encode(name, add_special_tokens=False)
        assert enc == [tk.convert_tokens_to_ids(name)], f"{name} 被拆成了 {enc}，模板对齐会错位"
    for s in ["人工智能", "Large language model", "混排：PyTorch 2.x 与中文。", "空格 与\t制表"]:
        back = tk.decode(tk.encode(s))
        assert back == s, f"ByteLevel 不可逆：{s!r} → {back!r}"


# ---------------------------------------------------------------- 5. 落盘产物
def test_config_points_at_the_right_special_tokens_and_files_exist(trained):
    """训练必须落全 4 个文件，且 config 的 bos/eos/pad 指向这套词表里真实存在的 token。"""
    for name in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        assert (trained / name).exists(), f"少了 {name}，下游 AutoTokenizer 加载会失败"
    tk = AutoTokenizer.from_pretrained(trained)
    assert tk.bos_token == "<|im_start|>", f"bos 应为 im_start，实际 {tk.bos_token}"
    assert tk.eos_token == "<|im_end|>", f"eos 应为 im_end，实际 {tk.eos_token}"
    assert tk.pad_token == "<|endoftext|>", f"pad 应为 endoftext，实际 {tk.pad_token}"
    cfg = json.loads((trained / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg["tokenizer_class"] == "PreTrainedTokenizerFast", "tokenizer_class 不对，transformers 会走慢速实现"
    assert "<|endoftext|>" not in cfg["additional_special_tokens"], \
        "endoftext 已作为 pad/unk 单列，不该再进 additional_special_tokens"


# ---------------------------------------------------------------- 6. 模板渲染
def test_chat_template_renders_multi_turn_with_thinking(trained):
    """模板要产出 `<|im_start|>role\\n内容<|im_end|>` 结构，assistant 段必须带 `<think>` 块。"""
    tk = AutoTokenizer.from_pretrained(trained)
    text = tk.apply_chat_template(
        [{"role": "user", "content": "你好"},
         {"role": "assistant", "content": "你好呀"}],
        tokenize=False)
    assert text.startswith("<|im_start|>user\n你好<|im_end|>"), f"user 段渲染不对：{text!r}"
    assert "<|im_start|>assistant\n<think>" in text, f"assistant 段没有思考块结构：{text!r}"
    assert "</think>" in text and "你好呀" in text, f"assistant 正文或思考块收尾缺失：{text!r}"
    gen = tk.apply_chat_template([{"role": "user", "content": "你好"}], tokenize=False,
                                 add_generation_prompt=True)
    assert gen.rstrip().endswith("<|im_start|>assistant") or "<|im_start|>assistant\n<think>" in gen, \
        f"生成前缀没有补上 assistant 起始：{gen!r}"


# ---------------------------------------------------------------- 7. 语料入口的边界
def test_get_texts_stops_at_max_lines(tmp_path):
    """`max_lines` 是快速试跑用：必须真的提前停，而不是读完整个语料再截断。"""
    corpus = write_corpus(tmp_path / "many.jsonl", n=40)
    assert len(list(T.get_texts(str(corpus), max_lines=3))) == 3
    assert len(list(T.get_texts(str(corpus), max_lines=0))) == 80, "max_lines=0 表示全部读取"
