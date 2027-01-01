"""另外两个入口脚本的训练循环：LoRA 微调与 DPO 偏好训练。

为什么值得单独写：这两条路径的**结构性差异正好是它们最贵的地方**——
    - LoRA：优化器只挂旁路参数，冻结的主干必须一动不动；裁剪也只针对 `lora_params`；
    - DPO：每个 batch 跑两次前向（参考模型 no_grad + 策略模型），前一半 chosen 后一半 rejected 的拼接顺序
      被 `dpo_loss` 依赖，错了不会报错，只会训练出错误的偏好。

所以判据不是「跑通就行」，而是把上面两句话各钉成一条断言。

边界：`iters=5` 而实际只有 2 个批次 → 不落保存分支（不写盘、不碰 lm_checkpoint）。
"""
import importlib
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")

from model.model_lora import apply_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

MODULES = ["trainer.train_lora", "trainer.train_dpo"]
SEQ = 16
BATCH = 2


def small_model():
    torch.manual_seed(0)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=512, max_position_embeddings=256, dropout=0.0, flash_attn=False)
    return MiniMindForCausalLM(cfg), cfg


def sft_loader(vocab_size=512):
    """LoRA 路径的 loader：`(input_ids, labels)` 二元组，拼成 list 就够 enumerate 用。"""
    g = torch.Generator().manual_seed(0)
    out = []
    for _ in range(2):
        ids = torch.randint(3, vocab_size, (BATCH, SEQ), generator=g)
        labels = ids.clone()
        labels[:, :2] = -100  # 指令段不监督
        out.append((ids, labels))
    return out


def dpo_loader(vocab_size=512, seq=SEQ):
    """DPO 路径的 loader：六路张量，chosen 与 rejected 必须**内容不同**，否则 logits 恒为 0、loss 恒为 log2。"""
    g = torch.Generator().manual_seed(1)
    out = []
    for _ in range(2):
        xc = torch.randint(3, vocab_size, (BATCH, seq), generator=g)
        xr = torch.randint(3, vocab_size, (BATCH, seq), generator=g)
        yc = torch.randint(3, vocab_size, (BATCH, seq), generator=g)
        yr = torch.randint(3, vocab_size, (BATCH, seq), generator=g)
        out.append({"x_chosen": xc, "x_rejected": xr, "y_chosen": yc, "y_rejected": yr,
                    "mask_chosen": torch.ones(BATCH, seq), "mask_rejected": torch.ones(BATCH, seq)})
    return out


def base_args(**kw):
    base = {"device": "cpu", "epochs": 1, "learning_rate": 1e-3, "warmup_ratio": 0.0, "accumulation_steps": 1,
            "grad_clip": 1.0, "log_interval": 1, "save_interval": 999,
            "save_dir": tempfile.mkdtemp(), "save_weight": "smoke", "lora_name": "smoke_lora"}
    base.update(kw)
    return SimpleNamespace(**base)


def run_lora():
    """LoRA：把主干全冻住、优化器只收旁路，然后调真 `train_epoch`。"""
    mod = importlib.import_module("trainer.train_lora")
    model, cfg = small_model()
    apply_lora(model, rank=4)
    lora_params, frozen = [], []
    for name, p in model.named_parameters():
        if "lora" in name:
            p.requires_grad = True
            lora_params.append(p)
        else:
            p.requires_grad = False
            frozen.append(p)
    model.train()
    opt = torch.optim.AdamW(lora_params, lr=1e-3)

    mod.args, mod.model, mod.optimizer = base_args(), model, opt
    mod.scaler, mod.autocast_ctx, mod.lm_config = torch.cuda.amp.GradScaler(enabled=False), nullcontext(), cfg

    before_lora = [p.detach().clone() for p in lora_params]
    before_frozen = [p.detach().clone() for p in frozen]
    mod.train_epoch(0, sft_loader(), 5, lora_params, 0, None)
    return {
        "lora_changed": sum(0 if torch.equal(b, p) else 1
                            for b, p in zip(before_lora, [q.detach() for q in lora_params])),
        "frozen_changed": sum(0 if torch.equal(b, p) else 1
                              for b, p in zip(before_frozen, [q.detach() for q in frozen])),
        "params": lora_params,
        "lr": opt.param_groups[0]["lr"],
        "frozen_count": len(frozen),
        "lora_count": len(lora_params),
    }


def run_dpo():
    """DPO：参考模型全程 no_grad，策略模型必须变。"""
    mod = importlib.import_module("trainer.train_dpo")
    model, cfg = small_model()
    ref_model, _ = small_model()
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.eval()
    model.train()
    policy_params = list(model.parameters())
    opt = torch.optim.AdamW(policy_params, lr=1e-3)

    mod.args, mod.model, mod.optimizer = base_args(), model, opt
    mod.scaler, mod.autocast_ctx = torch.cuda.amp.GradScaler(enabled=False), nullcontext()

    before_policy = [p.detach().clone() for p in policy_params]
    before_ref = [p.detach().clone() for p in ref_model.parameters()]
    mod.train_epoch(0, dpo_loader(), 5, ref_model, cfg, 0, None, 0.1)
    return {
        "policy_changed": sum(0 if torch.equal(b, p) else 1
                              for b, p in zip(before_policy, [q.detach() for q in policy_params])),
        "ref_changed": sum(0 if torch.equal(b, p) else 1
                           for b, p in zip(before_ref, [q.detach() for q in ref_model.parameters()])),
        "params": policy_params,
        "lr": opt.param_groups[0]["lr"],
    }


RUNNERS = {"trainer.train_lora": run_lora, "trainer.train_dpo": run_dpo}


@pytest.mark.parametrize("module_name", MODULES)
def test_train_epoch_is_finite_and_updates(module_name, capsys):
    """两条入口脚本：该变的变了、该冻的一动不动、学习率真的写进去了。"""
    res = RUNNERS[module_name]()
    out = capsys.readouterr().out

    assert res["lr"] > 0, f"{module_name} 的 LR 调度没有写进 optimizer（当前 {res['lr']}）"
    assert all(torch.isfinite(p).all() for p in res["params"]), f"{module_name} 训练后出现 nan/inf 参数"
    assert "Epoch:[1/1]" in out, f"{module_name} 的训练日志没有打出来"

    if module_name.endswith("train_lora"):
        assert res["lora_count"] > 0 and res["frozen_count"] > 0, "LoRA 用例没挂出旁路，前提不成立"
        assert res["lora_changed"] > 0, "LoRA 旁路一个参数都没变，梯度没回传到旁路"
        # 关键判据：冻结的主干必须一动不动，否则「只训旁路」的省显存结论是假的
        assert res["frozen_changed"] == 0, f"主干有 {res['frozen_changed']} 个张量被更新，冻结失效"
        assert "lora" in out.lower() or "Epoch:" in out
    else:
        assert res["policy_changed"] > 0, "DPO 策略模型一个参数都没变"
        assert res["ref_changed"] == 0, f"DPO 参考模型有 {res['ref_changed']} 个张量被更新，no_grad 没生效"
        assert "dpo_loss" in out, "DPO 日志缺少 dpo_loss 字段"
