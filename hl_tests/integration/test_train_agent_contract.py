"""Agent 入口脚本的契约：观察段不许当模型行为、工具失败不许抛出、奖励分项可加。

`trainer/train_agent.py` 是这里最大的空白（384 条语句、覆盖率 0%），而它最贵的三条性质都不报错：

    1. **工具观察段的 mask 必须是 0**。工具返回是「环境说的话」，不是模型的行为。
       如果观察段的 token 也进了策略梯度，模型会学着「说出工具会说的话」——训练不崩、奖励也不掉，
       但你训出来的是一个会自己编天气数据的模型。
    2. **工具执行必须失败闭合**（返回 `{"error": ...}`，不抛）。工具抛异常会中断整条 rollout，
       而模型恰恰需要学会「看到报错再自我纠正」。
    3. **奖励的每一项都要能分开看**：标签不配对扣分、工具对齐分、GT 命中率、未完成扣分、重复惩罚，
       最后裁剪到 [-3,3]。任何一项算错都不会报错，只是把模型往错误方向推。

另外钉两条结构性契约：G 条轨迹互不污染（深拷贝）、最后一步仍在调工具要标 unfinished。
"""
import importlib
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

VOCAB = 512
PAD, EOS = 0, 1
SEQ_LEN = 16


class Tok:
    """假 tokenizer：字符级编码（每字符一个 id），模板就是「逐条消息拼起来」。

    关键要求是模板**原样保留** assistant 内容：脚本靠往内容尾部插标记、再按标记切分来定位观察段边界，
    模板一改动内容，脚本就必须报错（这是对的，不能靠猜）。
    """

    pad_token_id, eos_token_id = PAD, EOS

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [(ord(c) % 400) + 8 for c in text]}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, tools=None,
                            open_thinking=False):
        body = "".join(f"<|{m['role']}|>{m['content']}" for m in messages)
        return body + ("<|assistant|>" if add_generation_prompt else "")


class Engine:
    """假采样引擎：按轮次吐出预设的回答，并记录被调用了几次。"""

    def __init__(self, turns, eos_each=False):
        self.turns = turns
        self.eos_each = eos_each
        self.calls = 0
        self.updated = 0

    def rollout(self, prompt_ids, attention_mask, num_generations, max_new_tokens, temperature):
        text = self.turns[min(self.calls, len(self.turns) - 1)]
        self.calls += 1
        ids = [int(t) for t in Tok()(text)["input_ids"]]
        if self.eos_each:
            ids = [*ids, EOS]
        return SimpleNamespace(
            completion_ids=torch.tensor([ids]),
            completion_mask=torch.ones(1, len(ids), dtype=torch.long),
            per_token_logps=torch.full((1, len(ids)), -0.5),
            completions=[text],
        )

    def update_policy(self, model):
        self.updated += 1


CALL = '<tool_call>{"name": "get_current_weather", "arguments": {"location": "北京"}}</tool_call>'


def build(seed=0):
    torch.manual_seed(seed)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=VOCAB, max_position_embeddings=256, dropout=0.0, flash_attn=False)
    return MiniMindForCausalLM(cfg), cfg


def tools_def(*names):
    return [{"type": "function", "function": {"name": n, "parameters": {}}} for n in names]


# ---------------------------------------------------------------- 1. 观察段 mask
def test_observation_tokens_are_not_model_behaviour():
    """工具观察段的 token：mask=0、logprob=0；且三条数组等长（token / mask / logprob 必须一一对应）。"""
    mod = importlib.import_module("trainer.train_agent")
    engine = Engine([CALL, "北京现在 28°C，晴天。"])  # 第一轮调工具，第二轮直接回答
    (final_output, _context, _prompt_ids, response_ids, mask, logps, _turns,
     unfinished) = mod.rollout_single(engine, Tok(), [{"role": "user", "content": "北京天气"}],
                                      tools_def("get_current_weather"), max_turns=3, device="cpu")
    assert engine.calls == 2, f"应跑两轮（调工具 + 收尾），实际 {engine.calls}"
    assert not unfinished, "第二轮没有工具调用，不该被判成截断"
    assert len(response_ids) == len(mask) == len(logps), "token / mask / logprob 长度不一致"
    assert 0 in mask, "整条轨迹里没有任何 mask=0 的位置，说明工具观察段根本没进序列"
    zero_at = [i for i, v in enumerate(mask) if v == 0]
    assert all(logps[i] == 0.0 for i in zero_at), "观察段的 logprob 不是 0，会被当成采样行为"
    # 观察段必须包含工具返回的内容（否则模型看不到结果，多轮就白跑了）
    obs_len = len(zero_at)
    assert obs_len > 0
    assert mask.count(1) > 0, "模型自己生成的 token 一个都没被标记"
    assert final_output == "北京现在 28°C，晴天。", "最后一轮输出取错"


def test_unfinished_marked_when_tool_call_at_last_turn():
    """最后一轮仍在调工具 = 轨迹被 max_turns 截断，必须标 unfinished（奖励里要扣分）。"""
    mod = importlib.import_module("trainer.train_agent")
    engine = Engine([CALL])  # 每轮都调工具
    *_, unfinished = mod.rollout_single(engine, Tok(), [{"role": "user", "content": "北京天气"}],
                                        tools_def("get_current_weather"), max_turns=2, device="cpu")
    assert unfinished, "两轮都在调工具却没标截断，unfinished 奖励项会失效"
    assert engine.calls == 2, f"max_turns=2 应正好两轮，实际 {engine.calls}"


# ---------------------------------------------------------------- 2. 工具失败闭合
def test_execute_tool_fails_closed():
    """四种失败都要变成 {"error": ...}：未知工具 / 未提供 / 参数无效 / 工具内部抛异常。"""
    mod = importlib.import_module("trainer.train_agent")
    assert "error" in mod.execute_tool("no_such_tool", {}), "未知工具没报错"
    assert "error" in mod.execute_tool("get_current_weather", {"location": "北京"}, {"calculate_math"}), \
        "用了样本未提供清单外的工具却没报错"
    assert "error" in mod.execute_tool("calculate_math", {}), "缺 expression 的调用没被判无效"
    boom = mod.execute_tool("calculate_math", {"expression": "__import__('os').getcwd()"})
    assert "error" in boom, f"求值器把危险表达式执行掉了：{boom}"
    assert len(boom["error"]) <= 80 + 20, "错误信息没有截断，会挤占上下文"
    ok = mod.execute_tool("get_current_weather", {"location": "北京"}, {"get_current_weather"})
    assert ok["temperature"] == "28°C", f"正常调用返回不对：{ok}"


# ---------------------------------------------------------------- 3. 奖励分项
def test_reward_components_are_separable():
    """有工具调用路径：GT 命中 +2.5、工具对齐 ±0.5×gap、未完成 -0.5、标签不配对 -0.5，全部裁到 [-3,3]。"""
    mod = importlib.import_module("trainer.train_agent")
    tools = tools_def("get_current_weather")
    gt = [["28"], ["28"], ["28"], ["28"]]  # 每条样本一个 gt 列表；写成字符串会被当成「两个字的标准答案」
    prompts = ["<|im_start|>user 北京天气<|im_end|>"] * 4
    good = f"{CALL} 北京 28°C 晴"
    unpaired = good.replace("</tool_call>", "")          # 标签不配对 → 额外扣 0.5
    extra = f"{CALL}{CALL} 北京 28°C 晴"                 # 多调一次 → tool_gap 罚 0.5
    r = mod.calculate_rewards(prompts, [good, unpaired, extra, good], gt, [tools] * 4,
                              num_gen=4, turn_outputs_batch=[[good], [unpaired], [extra], [good]],
                              unfinished_batch=[False, False, False, True], device="cpu")
    assert r[0] > r[1], f"标签不配对没有扣分：{r[0]} vs {r[1]}"
    assert r[0] > r[2], f"多调用工具没有扣分（tool_gap）：{r[0]} vs {r[2]}"
    assert r[0] > r[3], f"未完成轨迹没有扣分：{r[0]} vs {r[3]}"
    assert r[0] > 1.5, f"命中 GT 的满分轨迹奖励只有 {r[0]}，2.5×命中率没有生效"
    assert float(r.min()) >= -3.0 and float(r.max()) <= 3.0, f"奖励没被裁到 [-3,3]：{r}"


def test_gt_matching_tolerates_number_shapes():
    """GT 匹配：28 与 28.0 算命中、千分位逗号要去掉、文本忽略大小写、3.14 不许被拆成 3。"""
    mod = importlib.import_module("trainer.train_agent")
    assert mod.validate_gt_in_text("气温 28.0 度", ["28"]) == {"28"}, "28 与 28.0 没被判成同一个数"
    assert mod.validate_gt_in_text("总价 1,234 元", ["1234"]) == {"1234"}, "千分位逗号没去掉"
    assert mod.validate_gt_in_text("Say Hello World", ["hello"]) == {"hello"}, "文本匹配没忽略大小写"
    assert mod.validate_gt_in_text("圆周率 3.14", ["3"]) == set(), "小数点后的 4 被误抽成独立数字 3"


# ---------------------------------------------------------------- 4. 轨迹互不污染
def test_rollout_batch_does_not_mutate_source_messages():
    """G 条轨迹必须各用一份消息副本：原 messages_batch 一条都不许多、thinking 决定组内一致。"""
    mod = importlib.import_module("trainer.train_agent")
    engine = Engine([CALL, "北京 28°C"])
    messages = [[{"role": "user", "content": "北京天气"}, {"role": "tool", "content": "旧结果"}]]
    before = [dict(m) for m in messages[0]]
    out = mod.rollout_batch(engine, Tok(), messages, [tools_def("get_current_weather")], num_gen=2,
                            max_turns=3, thinking_ratio=0.0, device="cpu")
    assert len(messages[0]) == len(before), "rollout 把工具结果写回了原始 messages（没深拷贝）"
    assert messages[0] == before, "原始 messages 被就地修改了"
    assert len(out[0]) == 2, f"num_gen=2 应产出 2 条轨迹，实际 {len(out[0])}"
    assert len(out[2]) == 2 and len(out[3]) == 2, "轨迹数量与 prompt/token 数组不一致"


# ---------------------------------------------------------------- 5. 训练循环
def test_rl_train_epoch_runs_and_packs(tmp_path, capsys):
    """整条入口跑一步：超长轨迹左截断后仍能拼成 batch、参数有限、日志字段齐、保存边界同步引擎。"""
    mod = importlib.import_module("trainer.train_agent")
    model, cfg = build(0)
    ref_model, _ = build(0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    args = SimpleNamespace(device="cpu", epochs=1, num_generations=2, max_gen_len=32, thinking_ratio=0.0,
                           max_total_len=24, loss_type="cispo", epsilon=0.2, epsilon_high=5.0, beta=0.1,
                           accumulation_steps=1, grad_clip=1.0, log_interval=1, save_interval=999,
                           save_dir=str(tmp_path), save_weight="smoke", debug_mode=False, debug_interval=1,
                           learning_rate=1e-3)
    engine = Engine([CALL, "北京 28°C 晴"])
    mod.args, mod.model, mod.tokenizer, mod.lm_config = args, model, Tok(), cfg
    mod.optimizer, mod.scheduler = opt, scheduler
    mod.autocast_ctx, mod.scaler = nullcontext(), torch.cuda.amp.GradScaler(enabled=False)
    mod.lm_checkpoint = lambda *a, **k: None

    before = [p.detach().clone() for p in model.parameters()]
    batch = {"messages": [[{"role": "user", "content": "北京天气"}]] * 2,
             "tools": [tools_def("get_current_weather")] * 2, "gt": [["28"], ["28"]]}
    mod.rl_train_epoch(0, [batch], 1, engine, ref_model, None, 0, None, False)

    changed = sum(0 if torch.equal(b, p) else 1 for b, p in zip(before, [q.detach() for q in model.parameters()]))
    out = capsys.readouterr().out
    assert changed > 0, "训练一步后一个参数都没变"
    assert all(torch.isfinite(p).all() for p in model.parameters()), "训练把 nan/inf 写进了参数"
    for field in ("Epoch:[1/1]", "Reward:", "KL:", "Loss:", "AvgLen:", "LR:"):
        assert field in out, f"日志缺字段 {field}"
    assert engine.updated == 1, f"保存边界没有同步采样引擎（{engine.updated} 次）"
