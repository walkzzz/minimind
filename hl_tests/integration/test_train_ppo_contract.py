"""PPO 入口脚本（`trainer/train_ppo.py`）的契约：critic 热启动、信任域、早停不许漏。

PPO 是仓库里唯一同时动两个模型的训练脚本（actor + critic），也是唯一有「内层两次循环」的
（`ppo_update_iters` × minibatch）。这种结构里错了不报错的地方很多，这里钉住六条：

    1. **critic 必须从 actor 权重热启动**，且只热启动主干：`load_state_dict(strict=False)` 必须
       让主干逐位等于 actor，同时 `value_head` 保持自己那份随机初值。若把 `strict=False` 去掉，
       `value_head` 起始就是 0 也不影响跑，但价值估计会从「一片平」开始，收敛慢一大截。
    2. **早停时梯度必须是 0 而不是「不 backward」**。DDP 下若某张卡 `break` 掉不做 backward，
       其它卡会卡在 all-reduce 上死锁。所以代码写的是 `loss * 0.0` 再照常 backward。
       判据：把 `early_stop_kl` 设成 -1（必然触发）后，参数必须**逐位不变**且不抛异常；
       若是「改成不乘 0」，参数会动；若是「改成 break」，单卡也能过——所以这条只钉住「梯度为 0」。
    3. **ratio 必须真的是「当前策略 ÷ 采样时策略」**。把采样时 logprob 换成当前策略算出的
       logprob（正常情况下两者一致），`clipfrac` 必须恰好是 0.0000。这是一条**自洽性**判据：
       如果 `old_resp_logp` 被丢掉或换成 0，ratio 会飞掉、clipfrac 立刻不是 0。
    4. **回答长度截到第一个 eos**（eos 之后的填充进损失就是白算梯度）。
    5. **actor 与 critic 的优化器不许共享参数**：两个 `AdamW` 的参数集合必须不相交，
       否则 `zero_grad` 会互相踩，critic 的动量会把 actor 的梯度清掉一半。
    6. **`update_policy` 只在保存边界调用**（sglang 场景不同步，采样就一直用旧权重）。

另有两条「结构契约」用源码级断言钉住（不验数值、只验语句），以及一条**欺骗性**的等价判据：
PPO 里的 `calculate_rewards` 是 GRPO 那份的复制品，两份必须算出逐位相同的数——这类「复制粘贴
出来的第二份」最容易被只改一边，改了也不会有人发现，除非有这条用例。
"""
import importlib
import re
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")
F = torch.nn.functional

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

BATCH = 2          # 每批 prompt 数；PPO 每个 prompt 只采 1 条
PROMPT_LEN = 4
RESP_LEN = 6
VOCAB = 512
PAD, EOS = 0, 1
ROOT = Path(__file__).resolve().parents[2]


class Enc:
    """够用的 BatchEncoding 替身：PPO 既用 `enc.input_ids` 属性、也用 `enc["input_ids"]` 取值。"""

    def __init__(self, ids, mask):
        self.d = {"input_ids": ids, "attention_mask": mask}
        self.input_ids, self.attention_mask = ids, mask

    def to(self, device):
        return self

    def __getitem__(self, key):
        return self.d[key]

    def __setitem__(self, key, value):
        self.d[key] = value
        setattr(self, key, value)


class FakeTok:
    """假 tokenizer：prompt 一律编成固定长度的非 pad id。"""

    pad_token_id, eos_token_id = PAD, EOS

    def __call__(self, prompts, **kwargs):
        n = len(prompts)
        ids = torch.arange(3, 3 + PROMPT_LEN).repeat(n, 1).long()
        return Enc(ids, torch.ones_like(ids))


class FakeEngine:
    """假采样引擎：张量预先摆好，顺带记录 rollout 的入参和 update_policy 次数。"""

    def __init__(self, completion_ids, completion_mask, logps, texts):
        self.completion_ids = completion_ids
        self.completion_mask = completion_mask
        self.logps = logps
        self.texts = texts
        self.updated = 0
        self.seen = []

    def rollout(self, prompt_ids, attention_mask, num_generations, max_new_tokens, temperature):
        self.seen.append({"num_generations": num_generations, "max_new_tokens": max_new_tokens,
                          "temperature": temperature})
        rows = prompt_ids.size(0)
        assert rows == self.completion_ids.size(0), "PPO 每个 prompt 只采 1 条，行数必须等于 batch"
        output_ids = torch.cat([prompt_ids, self.completion_ids], dim=1)
        return SimpleNamespace(
            output_ids=output_ids,
            completion_ids=self.completion_ids,
            completions=self.texts,
            per_token_logps=self.logps,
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
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(3, VOCAB, (BATCH, RESP_LEN), generator=g)
    if eos_at is not None:
        ids[:, eos_at] = EOS
    return ids


def actor_logps(model, completion_ids):
    """按训练脚本的取数方式算「采样时 logprob」：整条序列前向 → 左移一位 → gather 到回答段位置。"""
    prompts = torch.arange(3, 3 + PROMPT_LEN).repeat(BATCH, 1).long()
    gen_out = torch.cat([prompts, completion_ids], dim=1)
    mask = (gen_out != PAD).long()
    logp_pos = torch.arange(RESP_LEN).unsqueeze(0).expand(BATCH, -1) + (PROMPT_LEN - 1)
    labels = gen_out[:, 1:]
    with torch.no_grad():
        logits = model(input_ids=gen_out, attention_mask=mask).logits[:, :-1]
        lp = F.log_softmax(logits, dim=-1).gather(2, labels.unsqueeze(-1)).squeeze(-1)
    return lp.gather(1, logp_pos)


class Wb:
    def __init__(self):
        self.rows = []

    def log(self, d):
        self.rows.append(d)


def run(iters=999, save_interval=999, early_stop_kl=0.25, accumulation=1, ppo_update_iters=1,
        mini_batch_size=BATCH, eos_at=None, logps="fixed", texts=None, zero_critic=False):
    """跑一次 ppo_train_epoch。

    logps="actor" 表示「采样日志概率用 actor 自己算的」，这是正常状态（ratio ≈ 1）；
    logps="fixed" 表示用一个对不上的常数，ratio 会飞——用于验证早停那条。
    """
    mod = importlib.import_module("trainer.train_ppo")
    actor, cfg = build(0)
    ref, _ = build(0)
    ref = ref.eval().requires_grad_(False)

    completion_ids = make_completions(eos_at)
    if zero_critic:
        class ZeroCritic(torch.nn.Module):
            def forward(self, input_ids=None, attention_mask=None, **kwargs):
                return torch.zeros(input_ids.size(0), input_ids.size(1))
        critic = ZeroCritic()
    else:
        critic = mod.CriticModel(cfg)
        critic.load_state_dict(actor.state_dict(), strict=False)
        critic = critic.to("cpu")

    args = SimpleNamespace(device="cpu", epochs=1, max_seq_len=768, max_gen_len=32,
                           debug_mode=False, debug_interval=1, debug_log_ratio=False,
                           accumulation_steps=accumulation, grad_clip=1.0, log_interval=1,
                           save_interval=save_interval, save_dir=tempfile.mkdtemp(), save_weight="smoke",
                           clip_epsilon=0.2, vf_coef=0.5, kl_coef=0.02, gamma=1.0, lam=0.95,
                           cliprange_value=0.2, ppo_update_iters=ppo_update_iters,
                           early_stop_kl=early_stop_kl, mini_batch_size=mini_batch_size)
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=0.0)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=5e-3, weight_decay=0.0)
    # T_max 给小值即可：这里只关心「会不会更新」，不关心学习率曲线的形状
    actor_sch = torch.optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=10)
    critic_sch = torch.optim.lr_scheduler.CosineAnnealingLR(critic_opt, T_max=10)

    if logps == "actor":
        lp = actor_logps(actor, completion_ids)
    else:
        lp = torch.full((BATCH, RESP_LEN), -1.0)

    if texts is None:
        # 一长一短：规则分不同 → 优势不退化，PPO 才有梯度可看
        texts = ["回答" * 20, "嗯"]

    engine = FakeEngine(completion_ids, torch.ones(BATCH, RESP_LEN, dtype=torch.long), lp, texts)

    mod.args, mod.tokenizer, mod.lm_config = args, FakeTok(), cfg
    mod.actor_model, mod.critic_model = actor, critic
    mod.actor_optimizer, mod.critic_optimizer = actor_opt, critic_opt
    mod.autocast_ctx = nullcontext()
    mod.lm_checkpoint = lambda *a, **k: None

    before = [p.detach().clone() for p in actor.parameters()]
    before_c = [p.detach().clone() for p in critic.parameters()]
    before_r = [p.detach().clone() for p in ref.parameters()]
    loader = [{"prompt": [f"<|im_start|>user 第{i}题<|im_end|>"] * BATCH} for i in range(2)]
    mod.ppo_train_epoch(0, loader, iters, engine, ref, actor_sch, critic_sch,
                        SimpleNamespace(get_score=lambda m, a: 0.0), 0, Wb())

    def changed(before_list, model):
        return sum(0 if torch.equal(b, p.detach()) else 1 for b, p in zip(before_list, model.parameters()))

    return {"changed": changed(before, actor), "critic_changed": changed(before_c, critic),
            "ref_changed": changed(before_r, ref), "updated": engine.updated, "seen": engine.seen,
            "actor": actor, "critic": critic, "completion_ids": completion_ids}


# ---------------------------------------------------------------- 1. critic 热启动
def test_critic_warms_from_actor_trunk_only():
    """`load_state_dict(strict=False)` 只搬主干：主干逐位等于 actor，value_head 保持自己的初值。"""
    mod = importlib.import_module("trainer.train_ppo")
    fresh_actor, cfg = build(0)
    critic = mod.CriticModel(cfg)
    head_before = critic.value_head.weight.detach().clone()

    # strict=True 必须先失败：actor 的 state_dict 里没有 value_head 的键，严格加载必然报缺键。
    # 这条反向断言证明「strict=False 是必需的」而不是随手写的。
    with pytest.raises(RuntimeError):
        critic.load_state_dict(fresh_actor.state_dict())

    critic.load_state_dict(fresh_actor.state_dict(), strict=False)

    for (name_a, pa), (name_c, pc) in zip(fresh_actor.named_parameters(), critic.named_parameters()):
        if name_a.startswith("lm_head"):
            continue
        if name_c.startswith("value_head"):
            break
        assert torch.equal(pa.detach(), pc.detach()), f"主干参数 {name_a} 没有被热启动搬过来"
    assert torch.equal(head_before, critic.value_head.weight.detach()), \
        "value_head 被 actor 的权重覆盖了——strict=False 应跳过它，价值头必须保持自己的初值"

    ids = torch.randint(3, VOCAB, (3, PROMPT_LEN + RESP_LEN))
    values = critic(input_ids=ids, attention_mask=torch.ones_like(ids))
    assert values.shape == (3, PROMPT_LEN + RESP_LEN), f"critic 每个位置应给一个价值标量，实际 {tuple(values.shape)}"
    assert torch.isfinite(values).all(), "价值估计出现 nan/inf"


# ---------------------------------------------------------------- 2. 一步训练
def test_one_step_moves_actor_and_critic_but_freezes_ref():
    """正常一步：actor 变、critic 变、ref 一动不动；且 PPO 每个 prompt 只采 1 条。"""
    res = run(early_stop_kl=1e6, iters=999, save_interval=999)
    assert res["changed"] > 0, "PPO 一步训练后 actor 一个张量都没变，信任域损失可能被写死成 0"
    assert res["critic_changed"] > 0, "critic 没被更新，价值网络等于没在学（GAE 的优势会用错的基线）"
    assert res["ref_changed"] == 0, "参考模型被更新了，KL 基准会漂"
    assert res["seen"] and all(s["num_generations"] == 1 for s in res["seen"]), \
        f"PPO 不该按组采样，实际 num_generations={[s['num_generations'] for s in res['seen']]}"


# ---------------------------------------------------------------- 3. 早停
def test_early_stop_zeroes_gradients_without_breaking_the_loop():
    """`early_stop_kl` 必然触发时：参数逐位不变（loss 乘了 0），但 forward-backward 必须照走。"""
    res = run(early_stop_kl=-1.0, ppo_update_iters=2)
    assert res["changed"] == 0, f"早停了还有 {res['changed']} 个 actor 张量被更新，说明 loss 没被乘 0"
    assert res["critic_changed"] == 0, f"早停了 critic 还在动（{res['critic_changed']} 个张量）"
    assert res["seen"], "早停用例没跑到采样，用例本身失效"


# ---------------------------------------------------------------- 4. 两个优化器
def test_actor_and_critic_optimizers_share_nothing():
    """actor 与 critic 的优化器参数集合必须不相交，且各自覆盖自己的全部参数。"""
    mod = importlib.import_module("trainer.train_ppo")
    actor, cfg = build(0)
    critic = mod.CriticModel(cfg)
    critic.load_state_dict(actor.state_dict(), strict=False)
    a_opt = torch.optim.AdamW(actor.parameters(), lr=1e-3)
    c_opt = torch.optim.AdamW(critic.parameters(), lr=5e-3)
    a_ids = {id(p) for g in a_opt.param_groups for p in g["params"]}
    c_ids = {id(p) for g in c_opt.param_groups for p in g["params"]}
    assert not (a_ids & c_ids), f"{len(a_ids & c_ids)} 个张量同时挂在两个优化器上，zero_grad 会互相踩"
    assert a_ids == {id(p) for p in actor.parameters()}, "actor 优化器漏掉了 actor 的参数"
    assert c_ids == {id(p) for p in critic.parameters()}, "critic 优化器漏掉了 critic 的参数"


# ---------------------------------------------------------------- 5. ratio 自洽
def test_clipfrac_is_zero_when_sampler_sees_the_same_weights(capsys):
    """采样日志概率就是 actor 自己算的 → ratio ≡ 1 → clipfrac 与近似 KL 都必须打印 0。"""
    run(early_stop_kl=0.25, logps="actor", ppo_update_iters=1, mini_batch_size=BATCH)
    out = capsys.readouterr().out
    assert "ClipFrac: 0.0000" in out, f"策略没动过却有样本被裁剪，old_resp_logp 可能不是采样时的值：{out[-400:]}"
    assert "Approx KL: 0.0000" in out, "同权重下近似 KL 不是 0，比值的分母用错了"


# ---------------------------------------------------------------- 6. eos 截断
def test_response_length_truncated_at_first_eos(capsys):
    """第 3 列放 eos → 有效回答长度必须报 4.00，而不是 6.00。"""
    run(eos_at=3, early_stop_kl=1e6, logps="actor")
    out = capsys.readouterr().out
    assert "Avg Response Len: 4.00" in out, f"eos 之后的填充进了损失：{out[-400:]}"


# ---------------------------------------------------------------- 7. 同步边界
def test_policy_synced_only_at_save_boundary():
    """不落保存分支时 0 次同步；save_interval=1 时每个批次 1 次（两批 → 2 次）。"""
    quiet = run(iters=999, save_interval=999, early_stop_kl=1e6, logps="actor")
    assert quiet["updated"] == 0, f"没到保存边界却同步了 {quiet['updated']} 次采样引擎"
    loud = run(iters=999, save_interval=1, early_stop_kl=1e6, logps="actor")
    assert loud["updated"] == 2, f"两个批次应有 2 次同步，实际 {loud['updated']} 次"


# ---------------------------------------------------------------- 8. 结构契约（源码级）
def test_reward_sits_on_last_valid_token_and_advantages_are_masked():
    """两处「位置」语义只在源码里可见，一改数值上照样跑，所以用语句级判据钉住。

    这是**结构契约**，不是数值契约：它只能证明「这几行没被改掉」，不能证明算式对。
    """
    src = (ROOT / "trainer/train_ppo.py").read_text(encoding="utf-8")
    flat = re.sub(r"\s+", " ", src)
    must = [
        # 外部奖励只放在「回答最后一个有效 token」上——GAE 才会把它沿时间步往回摊
        "last_idx = resp_lengths - 1",
        "token_rewards[torch.arange(B, device=args.device)[valid_resp], last_idx[valid_resp]] += rewards[valid_resp]",
        # 有效长度必须被 eos 截断，clamp(min=1) 保证不出现 0 长度
        "resp_lengths = torch.where(has_eos, eos_pos + 1, resp_lengths).long().clamp(min=1)",
        # 优势标准化后必须再乘一次掩码，填充位的优势要精确为 0
        "advantages = (advantages - adv_mean) * torch.rsqrt(adv_var + 1e-8) * resp_policy_mask",
        # 早停走的是「乘 0 后照常 backward」，不是 break
        "loss = (policy_loss + args.vf_coef * value_loss + aux_loss) * 0.0",
    ]
    missing = [s for s in must if s not in flat]
    assert not missing, f"这些关键语句没了：{missing}"


# ---------------------------------------------------------------- 9. 复制出来的那份打分
def test_ppo_reward_matches_grpo_reward():
    """PPO 的 `calculate_rewards` 是 GRPO 那份的复制品：同一批输入必须算出逐位相同的数。"""
    ppo = importlib.import_module("trainer.train_ppo")
    grpo = importlib.import_module("trainer.train_grpo")
    ppo.args = SimpleNamespace(device="cpu")
    grpo.args = SimpleNamespace(device="cpu", num_generations=1)
    rm = SimpleNamespace(get_score=lambda m, a: 0.0)
    prompts = [f"<|im_start|>user 题{i}<|im_end|>" for i in range(4)]
    responses = [
        "思考" * 20 + "</think>" + "答案" * 20,   # 格式完整、长度合规
        "嗯",                                      # 敷衍
        "思考" * 20 + "</think>" + "答案" * 20 + "</think>",  # 多写一个思考块
        "思考" * 5 + "</think>" + "答" * 3,        # 思考段太短
    ]
    a = ppo.calculate_rewards(prompts, responses, rm)
    b = grpo.calculate_rewards(prompts, responses, rm)
    assert torch.equal(a, b), f"两份打分已经漂了 —— PPO {a.tolist()} vs GRPO {b.tolist()}"
    assert a[0] > a[1], "完整回答不该低于敷衍回答（规则分本身失效了）"
    assert a[0] > a[2], "多写一个思考块要扣分"
    assert torch.isfinite(a).all(), "规则分出现 nan/inf"
