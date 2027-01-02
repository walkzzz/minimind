"""评分器：`trainer/trainer_utils.py` 的契约（这文件是十个训练脚本共用的脚手架，静默错最贵）。

为什么单独给它写契约：覆盖率只有 41%，而它里面全是「错了也不会报错、只会让训练慢慢变差」的东西：
学习率调度算错 → 损失曲线难看但不崩；断点换算错 → 续训日志分母错位；按批跳过写成按样本跳 →
已经训过的数据被重复训。这些都不会抛异常，只会让人怀疑模型。所以钉「能被机器判死」的那部分。

钉什么：
    1. `get_lr`：warmup 段线性、峰值正好等于 `lr`、退火段严格单调降到 `0.1·lr`；
       另外**如实钉住一个既有边界**：`current_step > total_steps` 时学习率会回升（没有 clamp）。
    2. `SkipBatchSampler`：按**批**跳过而不是按样本；跳过数超过批数时交出空、`__len__` 不为负；
       `skip_batches=0` 时必须与朴素分批逐批一致。
    3. `lm_checkpoint`：保存/加载往返一致、**`.tmp` 不残留**（原子写的意义）、无断点返回 `None`、
       卡数变化时 step 按比例换算、`kwargs` 里带 `state_dict` 的对象也被存下来。
    4. `get_model_params`：MoE 必须分开报「总参数」与「激活参数」，`active == total` 时只报一个数。
    5. `Logger` / `is_main_process`：非主进程必须闭嘴（否则多卡训练终端刷屏）。
    6. `resolve_dtype`：CPU 上不假装支持 bf16（原样返回，由调用方决定）。
"""
import types
from itertools import pairwise

import pytest
import torch
from torch import nn

from trainer.trainer_utils import (
    Logger,
    SkipBatchSampler,
    get_lr,
    get_model_params,
    is_main_process,
    lm_checkpoint,
    resolve_dtype,
)


# ---------------------------------------------------------------- 学习率调度
def test_warmup_is_linear_and_peaks_exactly_at_the_peak_lr():
    """warmup 段必须线性升到 `lr`，且**最后一步正好等于 lr**（除的是 warmup 而不是 warmup-1）。"""
    total, peak, ratio = 10, 1.0, 0.3
    warmup = int(ratio * total)                      # = 3
    for step in range(1, warmup + 1):
        assert get_lr(step, total, peak, ratio) == pytest.approx(peak * step / warmup), \
            f"第 {step} 步不在 warmup 直线上"
    assert get_lr(warmup, total, peak, ratio) == pytest.approx(peak), "warmup 末尾没到峰值"


def test_anneal_is_monotone_and_stops_at_one_tenth():
    """退火段：严格递减，且最后一步正好落在 `0.1·lr`——不是 0，也不是负数。"""
    total, peak, ratio = 20, 2.0, 0.1
    warmup = int(ratio * total)
    values = [get_lr(s, total, peak, ratio) for s in range(warmup + 1, total + 1)]
    assert all(b < a for a, b in pairwise(values)), f"退火段不是单调递减：{values}"
    assert values[-1] == pytest.approx(0.1 * peak), "最后一步没有落在 0.1·lr"
    assert all(v <= peak for v in values), "退火段超过了峰值"


def test_beyond_total_steps_the_lr_turns_back_up():
    """**如实钉住既有边界**：`current_step > total_steps` 时学习率会回升（没有 clamp）。

    这条不是「期望语义」，是现状：cos 越过 π 之后又开始上升。训练循环里的 step 由
    `total_steps` 决定，正常不该越过；但一旦 dataloader 长度估算错了，学习率会不声不响地
    回到 0.127·lr 这种值——所以先把它钉住，谁来改这个语义都必须改这条用例。
    """
    total, peak = 10, 1.0
    assert get_lr(total, total, peak, 0.1) == pytest.approx(0.1 * peak)
    assert get_lr(total + 1, total, peak, 0.1) > get_lr(total, total, peak, 0.1), \
        "越过 total_steps 后并未回升——语义变了，请更新这条用例与报告里的记录"


# ---------------------------------------------------------------- 按批跳过
def _batches(seq, size):
    return [list(seq[i:i + size]) for i in range(0, len(seq), size)]


def test_skip_batch_sampler_skips_whole_batches_not_samples():
    """按样本跳会让已训数据被重复训：必须是整批整批地丢。"""
    indices = list(range(10))
    sampler = SkipBatchSampler(indices, batch_size=3, skip_batches=2)
    assert list(sampler) == [[6, 7, 8], [9]], "跳过的不是前两个整批"
    assert len(sampler) == 2 == len(_batches(indices, 3)) - 2


def test_skip_batch_sampler_never_returns_negative_length_and_drops_unfinished_tail():
    """跳过数超过批数时：交出空、`__len__` 给 0（不许返回负数，那会让 step 计数直接出事）。"""
    indices = list(range(10))                        # 4 批（3+3+3+1）
    sampler = SkipBatchSampler(indices, batch_size=3, skip_batches=4)
    assert list(sampler) == [], "整轮都在跳过，却还交出了尾部批"
    assert len(sampler) == 0, f"len 应是 0，实际 {len(sampler)}"

    over = SkipBatchSampler(indices, batch_size=3, skip_batches=99)
    assert list(over) == [] and len(over) == 0, "跳过数大于批数时 len 变成负数了"


def test_skip_batch_sampler_with_zero_skip_equals_plain_batching():
    """`skip_batches=0` 必须等价于朴素分批——否则续训的第一步就会错位。"""
    indices = list(range(10))
    sampler = SkipBatchSampler(indices, batch_size=4, skip_batches=0)
    assert list(sampler) == _batches(indices, 4) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert len(sampler) == 3


# ---------------------------------------------------------------- 断点
def _lm_config(hidden_size=64, use_moe=False):
    return types.SimpleNamespace(hidden_size=hidden_size, use_moe=use_moe)


def test_checkpoint_roundtrip_is_atomic_and_leaves_no_tmp_file(tmp_path):
    """存进去、读出来要一致；并且 `.tmp` 不许残留——残留就是原子替换没做（断电会半文件）。"""
    model = nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    cfg = _lm_config()
    lm_checkpoint(cfg, weight="full_sft", model=model, optimizer=optimizer,
                  epoch=2, step=7, save_dir=str(tmp_path))
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["full_sft_64_resume.pth"], f"落盘文件不对：{files}"

    ckp = lm_checkpoint(cfg, weight="full_sft", save_dir=str(tmp_path))
    assert ckp["epoch"] == 2 and ckp["step"] == 7
    assert ckp["world_size"] == 1, "单进程保存时 world_size 必须是 1"
    assert ckp["model"]["weight"].shape == (4, 4)


def test_checkpoint_keeps_stateful_kwargs_and_drops_none(tmp_path):
    """kwargs 里带 `state_dict()` 的对象（典型是 GradScaler）要落盘；值为 None 的不要占位。"""
    class WithState:
        def state_dict(self):
            return {"scale": 123.0}

    cfg = _lm_config()
    lm_checkpoint(cfg, weight="lora", model=nn.Linear(2, 2),
                  optimizer=torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=0.1),
                  save_dir=str(tmp_path), scaler=WithState(), nothing=None)
    ckp = lm_checkpoint(cfg, weight="lora", save_dir=str(tmp_path))
    assert ckp["scaler"] == {"scale": 123.0}, "带 state_dict 的 kwargs 没被存下来"
    assert "nothing" not in ckp, "值为 None 的 kwargs 不该占位"


def test_checkpoint_rescales_step_when_world_size_changes(tmp_path, capsys):
    """卡数变化时 step 按比例换算：8 卡 100 步 ≈ 1 卡 800 步，且要吼一声告诉人。"""
    cfg = _lm_config()
    torch.save({"model": {}, "epoch": 0, "step": 100, "world_size": 8},
               tmp_path / "full_sft_64_resume.pth")
    ckp = lm_checkpoint(cfg, weight="full_sft", save_dir=str(tmp_path))
    assert ckp["step"] == 800, f"step 换算错了：{ckp['step']}"
    out = capsys.readouterr().out
    assert "GPU数量变化" in out and "800" in out, f"换算没被吼出来：{out!r}"


def test_checkpoint_returns_none_when_there_is_nothing_to_resume(tmp_path):
    """没有断点就返回 None，让调用方按「从头训练」处理——不许抛异常。"""
    cfg = _lm_config()
    assert lm_checkpoint(cfg, weight="ppo", save_dir=str(tmp_path)) is None
    assert (tmp_path / "ppo_64_resume.pth").exists() is False


# ---------------------------------------------------------------- 参数量口径
class _MoEStub(nn.Module):
    """最小 MoE 骨架：4 个路由专家 + 1 个共享专家 + 一个稠密头（名字必须带 `mlp.experts.0.`）。"""

    def __init__(self, n_experts=4):
        super().__init__()
        self.mlp = nn.ModuleDict({
            "experts": nn.ModuleList([nn.Linear(1000, 1000, bias=False) for _ in range(n_experts)]),
            "shared_experts": nn.ModuleList([nn.Linear(500, 500, bias=False)]),
        })
        self.head = nn.Linear(3, 3, bias=False)


def test_get_model_params_reports_active_apart_from_total_for_moe(capsys):
    """MoE 必须分开报：总额决定显存，激活数决定算力。两个数混成一个，容量规划就全错。"""
    model = _MoEStub(n_experts=4)
    cfg = types.SimpleNamespace(n_routed_experts=4, num_experts_per_tok=1, n_shared_experts=1)
    get_model_params(model, cfg)
    out = capsys.readouterr().out.strip()
    # 手算：总额 = 4×1.0M + 1×0.25M + 9 ≈ 4.25M；激活 = 9 + 1.0M + 0.25M ≈ 1.25M
    assert "4.25M" in out and "-A" in out and "1.25M" in out, f"MoE 口径没分开报：{out!r}"


def test_get_model_params_accepts_both_config_namings_and_prints_one_number_for_dense(capsys):
    """稠密模型（激活数 == 专家数）只报一个数；`num_experts` 与 `n_routed_experts` 两种命名都要吃。"""
    model = _MoEStub(n_experts=2)
    cfg = types.SimpleNamespace(num_experts=2, num_experts_per_tok=2, n_shared_experts=1)
    get_model_params(model, cfg)
    out = capsys.readouterr().out.strip()
    assert "-A" not in out, f"激活数等于总数时不该再报激活参数：{out!r}"
    assert "2.25M" in out, f"总额算错了：{out!r}"


# ---------------------------------------------------------------- 日志与精度
def test_logger_is_silent_on_non_main_process(capsys, monkeypatch):
    """DDP 下只有 rank 0 出声；其余进程必须闭嘴，否则多卡终端全是重复行。"""
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_rank", lambda: 1)
    assert is_main_process() is False
    Logger("这行不该出现")
    assert capsys.readouterr().out == ""

    monkeypatch.setattr("torch.distributed.get_rank", lambda: 0)
    assert is_main_process() is True
    Logger("这行该出现")
    assert "这行该出现" in capsys.readouterr().out


def test_resolve_dtype_does_not_pretend_bf16_on_cpu(monkeypatch):
    """CPU 上不能「假装支持 bf16」：原样返回，让调用方自己决定退到 fp32。"""
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert resolve_dtype("bfloat16", "cpu") == "bfloat16"
    assert resolve_dtype("float16", "cpu") == "float16"
    # 要求 fp16 时不去碰 cuda 分支（不依赖显卡存在与否）
    assert resolve_dtype("float16", "cuda:0") == "float16"

def test_checkpoint_write_goes_through_a_tmp_path_and_os_replace():
    """原子写没法靠「最终文件集合」证明（直接覆盖也能只留一个文件），所以钉源码：

    `torch.save` 的目标必须是 `resume_path + ".tmp"`，随后 `os.replace` 一次替换。
    删掉其中任一句，这条红——这是把「断电不留半文件」变成可比对的判据。
    """
    import inspect

    src = inspect.getsource(lm_checkpoint)
    assert "resume_tmp = resume_path + '.tmp'" in src, "没有走 .tmp 中转"
    assert "torch.save(resume_data, resume_tmp)" in src, "torch.save 的目标不是 .tmp"
    assert "os.replace(resume_tmp, resume_path)" in src, "没有用 os.replace 做原子替换"

# ---------------------------------------------------------------- 种子、bf16 回退、奖励模型
def test_setup_seed_makes_python_numpy_and_torch_reproducible(monkeypatch):
    """同一个种子必须让三套随机源都复现，并关掉 cudnn 的自动算法选择——否则「同配置不同结果」。"""
    import random

    import numpy as np

    import trainer.trainer_utils as tu

    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False, raising=False)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True, raising=False)

    tu.setup_seed(20270102)
    first = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    tu.setup_seed(20270102)
    second = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert first == second, f"同种子两轮不一致：{first} vs {second}"
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_resolve_dtype_falls_back_to_fp16_when_card_lacks_native_bf16(monkeypatch, capsys):
    """「要求 bf16 + 在 CUDA + 卡不原生支持」三者同时成立才回退 fp16，并且必须吼出来。"""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "GTX-1080Ti")
    assert resolve_dtype("bfloat16", "cuda:0") == "float16"
    assert "不原生支持 bfloat16" in capsys.readouterr().out

    # 卡真的支持时不许降级（including_emulation=False 这个参数必须被传下去）
    seen = {}
    def supported(including_emulation=True):
        seen["flag"] = including_emulation
        return True
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)
    assert resolve_dtype("bfloat16", "cuda:0") == "bfloat16"
    assert seen["flag"] is False, "没有拒绝「软件模拟 bf16」这条路径"


def _reward_stub(score_value, captured):
    class Tok:
        @staticmethod
        def from_pretrained(path, **kw):
            return ("tok", path)

    class M:
        @staticmethod
        def from_pretrained(path, **kw):
            return M()

        def to(self, device):
            return self

        def eval(self):
            return self

        def get_score(self, tokenizer, messages):
            captured.append(messages)
            return score_value

    return Tok, M


@pytest.mark.parametrize("raw,clipped", [(9.0, 3.0), (-9.0, -3.0), (0.5, 0.5)])
def test_reward_model_clips_scores_to_three(monkeypatch, raw, clipped):
    """奖励必须裁到 [-3, 3]：极端分主导优势估计时，PPO 的梯度会被一两句话带跑。"""
    import trainer.trainer_utils as tu

    captured = []
    tok_cls, mdl_cls = _reward_stub(raw, captured)
    monkeypatch.setattr(tu, "AutoTokenizer", tok_cls)
    monkeypatch.setattr(tu, "AutoModel", mdl_cls)

    rm = tu.LMForRewardModel("dummy-model", device="cpu")
    score = rm.get_score([{"role": "user", "content": "1+1=?"},
                          {"role": "assistant", "content": "2"}], "答案是 2")
    assert score == clipped, f"裁剪错了：{raw} -> {score}"

    eval_messages = captured[-1]
    assert eval_messages[0]["role"] == "user" and eval_messages[1]["role"] == "assistant"
    assert "以上是对话历史" in eval_messages[0]["content"], "多轮历史没有被拼进同一条消息"
    assert "user: 1+1=?" in eval_messages[0]["content"], "历史里的角色前缀丢了"


def test_reward_model_with_single_message_uses_query_only(monkeypatch):
    """只有一条消息时不该拼「以上是对话历史」这种空壳前缀。"""
    import trainer.trainer_utils as tu

    captured = []
    tok_cls, mdl_cls = _reward_stub(0.0, captured)
    monkeypatch.setattr(tu, "AutoTokenizer", tok_cls)
    monkeypatch.setattr(tu, "AutoModel", mdl_cls)
    tu.LMForRewardModel("dummy", device="cpu").get_score([{"role": "user", "content": "只问一句"}], "答")
    assert captured[-1][0]["content"] == "只问一句"


def test_checkpoint_records_wandb_run_id_from_both_interfaces(tmp_path):
    """续训要把曲线接回原来那条 wandb run：`get_run().id` 与直接 `.id` 两种写法都要吃。"""
    class WithGetRun:
        def get_run(self):
            return types.SimpleNamespace(id="run-abc")

    class WithId:
        id = "run-xyz"

    cfg = _lm_config()
    for wandb, want in ((WithGetRun(), "run-abc"), (WithId(), "run-xyz")):
        lm_checkpoint(cfg, weight="dpo", model=nn.Linear(2, 2),
                      optimizer=torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=0.1),
                      save_dir=str(tmp_path), wandb=wandb)
        got = lm_checkpoint(cfg, weight="dpo", save_dir=str(tmp_path))["wandb_id"]
        assert got == want, f"wandb_id 没记对：{got} vs {want}"
