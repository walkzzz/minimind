"""GRPO 入口脚本的训练循环：组内归一化、优势为 0 就不动、KL 能读出真实偏离。

这三条是 GRPO「省掉 critic」的全部理由，也都是错了不报错的那类：
    1. 优势必须是**组内**标准化的（`(r - mean_g) / (std_g + 1e-4)`）。若误用全局均值/方差，
       两组量级不同的奖励会被拉成同一把尺，「相对好坏」就变成了「绝对好坏」，训练仍能跑，收益消失。
       判据：喂两组量级差 1000 倍的奖励，日志里的 `Adv Std` 必须是 1.00、`Adv Mean` 必须是 0。
    2. 优势全 0 时必须一个参数都不动。G 条回答奖励完全相同是真实会发生的退化情形
       （温度过低、奖励模型摆烂），此时若参数还在动，说明有别的梯度通道在偷偷起作用。
    3. `kl_ref` 必须是 k3 估计量 `exp(d) - d - 1`：恒非负、d=0 处为 0。若写成原始比值或符号写反，
       读数会变负而训练照跑，KL 约束就形同废纸。

另外钉两条结构性契约：
    4. 回答掩码必须截到**第一个 eos** 为止（eos 之后的 token 是填充，进损失就是白算梯度）；
    5. 采样引擎的 `update_policy` 必须在保存边界被调用（sglang 场景不同步，采样就一直在用旧权重）。

边界：多数用例把 `iters` 设得大于批次数，避免落保存分支（不写盘）。
"""
import importlib
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

BATCH = 2          # 每批 prompt 数
GROUP = 3          # 每个 prompt 采样几条
PROMPT_LEN = 4
RESP_LEN = 6
VOCAB = 512
PAD, EOS = 0, 1


class Enc:
    """够用的 BatchEncoding 替身：只要支持 .to() 与 ["input_ids"]。"""

    def __init__(self, ids, mask):
        self.d = {"input_ids": ids, "attention_mask": mask}

    def to(self, device):
        return self

    def __getitem__(self, key):
        return self.d[key]

    def __setitem__(self, key, value):
        # 脚本会把截断后的 prompt 写回 batch，替身必须支持原地赋值
        self.d[key] = value


class FakeTok:
    """假 tokenizer：prompt 一律编成固定长度的非 pad id。"""

    pad_token_id, eos_token_id = PAD, EOS

    def __call__(self, prompts, **kwargs):
        n = len(prompts)
        ids = torch.arange(3, 3 + PROMPT_LEN).repeat(n, 1).long()
        return Enc(ids, torch.ones_like(ids))


class FakeEngine:
    """假采样引擎：返回预先摆好的张量，并记录 update_policy 被调了几次。"""

    def __init__(self, completion_ids, completion_mask):
        self.completion_ids = completion_ids
        self.completion_mask = completion_mask
        self.updated = 0

    def rollout(self, prompt_ids, attention_mask, num_generations, max_new_tokens, temperature):
        rows = prompt_ids.size(0) * num_generations
        assert rows == self.completion_ids.size(0), "假引擎的行数必须等于 B*G"
        prompt = prompt_ids.repeat_interleave(num_generations, dim=0)
        output_ids = torch.cat([prompt, self.completion_ids], dim=1)
        return SimpleNamespace(
            output_ids=output_ids,
            completion_ids=self.completion_ids,
            completions=[f"回答{i}" for i in range(rows)],
            # 采样时的 logprob：故意取一组固定负数，保证 ratio 恒为 1（策略没动过）
            per_token_logps=torch.full((rows, RESP_LEN), -1.0),
            prompt_lens=torch.full((rows,), PROMPT_LEN, dtype=torch.long),
            completion_mask=self.completion_mask,
        )

    def update_policy(self, model):
        self.updated += 1


def build(seed=0):
    torch.manual_seed(seed)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=VOCAB, max_position_embeddings=256, dropout=0.0, flash_attn=False)
    return MiniMindForCausalLM(cfg), cfg


def make_completions(eos_at=None):
    """构造回答 id：[B*G, RESP_LEN]，全为非 pad；eos_at 指定在第几列放一个 eos（后面仍跟垃圾 token）。"""
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(3, VOCAB, (BATCH * GROUP, RESP_LEN), generator=g)
    if eos_at is not None:
        ids[:, eos_at] = EOS
    return ids


class Wb:
    """wandb 替身：只接 log(dict)。"""

    def __init__(self):
        self.rows = []

    def log(self, d):
        self.rows.append(d)


def run(rewards=None, iters=999, save_interval=999, eos_at=None, ref_shift=0.0,
        accumulation=1, loss_type="cispo"):
    """跑一次 grpo_train_epoch。rewards=None 表示让脚本自己算（走 calculate_rewards）。"""
    mod = importlib.import_module("trainer.train_grpo")
    model, cfg = build(0)
    ref_model, _ = build(0)
    if ref_shift:
        # 参考模型必须与策略不同，KL 才有真值；同权重时 d 恒为 0，用例会空转
        with torch.no_grad():
            for p in ref_model.parameters():
                p.add_(torch.randn_like(p) * ref_shift)

    args = SimpleNamespace(device="cpu", epochs=1, num_generations=GROUP, max_seq_len=768, max_gen_len=32,
                           debug_mode=False, debug_interval=1, accumulation_steps=accumulation, grad_clip=1.0,
                           log_interval=1, save_interval=save_interval, save_dir=tempfile.mkdtemp(),
                           save_weight="smoke", loss_type=loss_type, epsilon=0.2, epsilon_high=5.0, beta=0.1,
                           learning_rate=1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)  # 无权重衰减，优势为 0 才能证明「一点没动」
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    engine = FakeEngine(make_completions(eos_at), torch.ones(BATCH * GROUP, RESP_LEN, dtype=torch.long))

    mod.args, mod.model, mod.optimizer, mod.scheduler = args, model, opt, scheduler
    mod.tokenizer, mod.lm_config = FakeTok(), cfg
    mod.autocast_ctx, mod.scaler = nullcontext(), torch.cuda.amp.GradScaler(enabled=False)
    mod.lm_checkpoint = lambda *a, **k: None  # 保存分支只验证调用时序，不写盘

    if rewards is not None:
        # 打完猴子补丁必须在收尾复原：模块是缓存对象，漏了复原的 lambda 会污染后面的用例
        orig = mod.calculate_rewards
        mod.calculate_rewards = lambda prompts, responses, rm: rewards.to(torch.float32)

    wb = Wb()
    before = [p.detach().clone() for p in model.parameters()]
    before_ref = [p.detach().clone() for p in ref_model.parameters()]
    loader = [{"prompt": [f"<|im_start|>user 第{i}题<|im_end|>"] * BATCH} for i in range(2)]
    mod.grpo_train_epoch(0, loader, iters, engine, ref_model, SimpleNamespace(get_score=lambda m, a: 0.5),
                        0, wb, False)
    if rewards is not None:
        mod.calculate_rewards = orig

    changed = sum(0 if torch.equal(b, p) else 1
                  for b, p in zip(before, [q.detach() for q in model.parameters()]))
    ref_changed = sum(0 if torch.equal(b, p) else 1
                      for b, p in zip(before_ref, [q.detach() for q in ref_model.parameters()]))
    return {"changed": changed, "ref_changed": ref_changed, "updated": engine.updated,
            "rows": wb.rows, "params": list(model.parameters())}


def test_group_wise_advantage_normalization(capsys):
    """两组奖励量级差 1000 倍：组内标准化后 Adv Std 必须是 1、Adv Mean 必须是 0。"""
    rewards = torch.tensor([0.1, 0.1, 0.1, 100.0, 200.0, 300.0])
    res = run(rewards=rewards)
    assert res["rows"], "wandb 一条都没记，监控字段无从判断"
    last = res["rows"][-1]
    assert abs(last["advantages_mean"]) < 1e-3, f"Adv Mean={last['advantages_mean']}，组内均值没被消成 0（可能用了全局均值）"
    # 第 0 组三条奖励完全相同 → 该组优势必须全 0；第 1 组被拉成 ±1.2247；合并后（无偏）标准差 = sqrt(3/5) = 0.7746。
    # 若误用全局均值/方差，两组会被一起拉成同一把尺，这个数会回到 1.0 附近——这就是判据。
    assert abs(last["advantages_std"] - 0.7746) < 1e-2, (
        f"Adv Std={last['advantages_std']}，既不是 0.7746（组内标准化，同分组应被消成 0）"
        f"，也不是 1.0（全局标准化会把两组拉平）")
    out = capsys.readouterr().out
    assert "Adv Std: 0.7746" in out, "日志里的 Adv Std 与真实优势不一致"
    assert all(torch.isfinite(p).all() for p in res["params"]), "归一化后参数出现 nan/inf"


def test_zero_advantage_moves_nothing(capsys):
    """G 条回答奖励完全相同 → 优势全 0 → 一个参数都不许动（零星梯度也算违规）。"""
    rewards = torch.tensor([5.0] * (BATCH * GROUP))
    res = run(rewards=rewards)
    out = capsys.readouterr().out
    assert res["changed"] == 0, f"优势全 0 却有 {res['changed']} 个张量被更新，说明还有别的梯度通道"
    assert "Adv Std: 0.0000" in out, "日志没报出优势全 0 这个退化状态，监控看不到它"


def test_kl_ref_non_negative_and_real(capsys):
    """参考模型与策略不同权重时，kl_ref 必须是正的 k3 值（d=0 处为 0，恒非负）。"""
    res = run(ref_shift=0.05, iters=1)
    assert res["rows"], "wandb 没记 kl_ref"
    kl = res["rows"][0]["kl_ref"]
    assert kl > 0, f"权重被扰动过却 kl_ref={kl}，k3 估计量可能被短路或符号写反"
    same = run(ref_shift=0.0, iters=1)  # 同权重：d=0，KL 必须精确为 0
    assert abs(same["rows"][0]["kl_ref"]) < 1e-6, f"同权重下 kl_ref={same['rows'][0]['kl_ref']}，说明 KL 不是 exp(d)-d-1"


def test_response_truncated_at_eos(capsys):
    """回答掩码必须截到第一个 eos（第 3 列放 eos → 有效长度 4，而不是 6）。"""
    res = run(rewards=torch.tensor([0.1, 0.2, 0.3, 0.3, 0.2, 0.1]), eos_at=3, iters=1)
    out = capsys.readouterr().out
    assert "Avg Response Len: 4.00" in out, f"eos 之后的垃圾 token 进了损失：{out[-400:]}"
    assert res["ref_changed"] == 0, "参考模型被更新了，KL 基准会漂"


def test_policy_synced_only_at_save_boundary():
    """update_policy 只在保存边界调用：不落保存分支时 0 次，save_interval=1 时每步 1 次。"""
    quiet = run(rewards=torch.tensor([0.1, 0.2, 0.3, 0.3, 0.2, 0.1]), iters=999, save_interval=999)
    assert quiet["updated"] == 0, f"没到保存边界却同步了 {quiet['updated']} 次采样引擎"
    loud = run(rewards=torch.tensor([0.1, 0.2, 0.3, 0.3, 0.2, 0.1]), iters=999, save_interval=1)
    assert loud["updated"] == 2, f"两个批次应有 2 次同步，实际 {loud['updated']} 次"


def test_rule_rewards_are_shaped():
    """规则分本身要有区分度：太短扣分、思考块长度合适加分、多个思考块要倒扣。"""
    mod = importlib.import_module("trainer.train_grpo")
    # 一个 prompt 只采样 1 条 → 三个场景各占一个 prompt，索引与 responses 一一对应
    mod.args = SimpleNamespace(device="cpu", num_generations=1)
    rm = SimpleNamespace(get_score=lambda m, a: 0.0)
    prompts = [f"<|im_start|>user 题目{i}<|im_end|>" for i in range(3)]
    good = "思考" * 20 + "</think>" + "答案" * 20
    short = "嗯"
    twice = "思考" * 20 + "</think>" + "答案" * 20 + "</think>"
    r = mod.calculate_rewards(prompts, [good, short, twice], rm)
    assert r[0] > r[1], f"完整回答 {r[0]} 不该低于敷衍回答 {r[1]}"
    assert r[0] > r[2], f"多写一个思考块要扣分：{r[0]} vs {r[2]}"
    assert torch.isfinite(r).all(), "规则分出现 nan/inf"
