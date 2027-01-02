"""三个训练入口脚本的「同构对账」——把「同一段逻辑抄了两遍、只改了一处」这类漂移钉死在门禁里。

为什么需要这个：`train_pretrain` / `train_full_sft` / `train_lora` 是**同一套骨架的三份拷贝**
（轮循环、skip 续训、梯度累积边界、MoE 后缀、断点参数、日志格式……）。这种结构最贵的缺陷不是「写错」，
而是**只改其中一份**：上一轮变异 M10（把 pretrain 的 `len(loader) + skip` 改成 `len(loader)`）就漏网了，
原因是当时只有一条用例跑到了 full_sft 的续训分支——三份拷贝里坏了一份，另两份还是绿的。

做法借自 HiveMind 的算子目录对账（`operators/catalog.json` 是单一事实源，`check_catalog.py` 做
「目录 ↔ 两翼源码」的逐项静态对账，439 项、`failed: 0` 才算对齐）。这里把同一套纪律搬到本仓：
    - **事实源就是本文件的 `FEATURES`**：每个骨架特征声明「它必须出现在哪几个脚本里」；
    - 对账是纯静态的（读源码文本，不 import、不跑训练），毫秒级，能进每次提交的门禁；
    - 差异是**显式声明**的：比如 `torch.compile` 只在 pretrain/full_sft 里真的开编译，
      lora 是「强制关掉」——这不是漂移，所以它的期望集里没有 lora；哪天 lora 也开始编译，这条会先红。

判据（一点都不玄）：`checks = 特征数 × 脚本数`，全部符合期望才算 `failed: 0`。
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ("trainer/train_pretrain.py", "trainer/train_full_sft.py", "trainer/train_lora.py")
SHORT = {"trainer/train_pretrain.py": "pretrain",
         "trainer/train_full_sft.py": "full_sft",
         "trainer/train_lora.py": "lora"}
ALL3 = SCRIPTS
TWO_FULL = ("trainer/train_pretrain.py", "trainer/train_full_sft.py")

# 单一事实源：特征 → (正则, 必须在哪些脚本里出现)。加/改骨架特征时，先改这里再改脚本，反之亦然。
FEATURES = [
    ("epoch_loop", "按 start_epoch 起跑的轮循环",
     r"for epoch in range\(start_epoch, args\.epochs\)", ALL3),
    ("per_epoch_reseed", "每轮重设种子（保证数据顺序可复现）",
     r"setup_seed\([^\n]*\+ epoch\)", ALL3),
    ("shuffle_indices", "单卡时按 seed 打乱索引",
     r"torch\.randperm\(len\(train_ds\)\)", ALL3),
    ("skip_batch_sampler", "续训时按批跳过（不是按样本）",
     r"SkipBatchSampler\(train_sampler or indices, args\.batch_size, skip\)", ALL3),
    ("resume_step_from_ckp", "断点里的 step 决定从哪续",
     r"start_step = ckp_data\.get\('step', 0\)", ALL3),
    ("skip_bound_to_first_epoch", "只有续训的那一轮才跳过",
     r"skip = start_step if \(epoch == start_epoch and start_step > 0\) else 0", ALL3),
    ("iters_includes_skip", "iters 分母含 skip（否则 LR 与 ETA 错位）",
     r"len\(loader\) \+ skip", ALL3),
    ("skip_log", "续训必须留下可核对的日志",
     r"跳过前\{start_step\}个step", ALL3),
    ("accumulation_boundary", "梯度累积的实际更新边界",
     r"step % args\.accumulation_steps == 0 or step == iters", ALL3),
    ("grad_clip", "更新前必须裁剪",
     r"clip_grad_norm_", ALL3),
    ("log_format", "训练日志字段口径一致（loss / logits_loss / aux_loss / lr）",
     r"Epoch:\[\{epoch \+ 1\}/\{args\.epochs\}\]\(\{step\}/\{iters\}\), loss: \{current_loss:\.4f\}.*logits_loss", ALL3),
    ("moe_suffix", "MoE 产物名带后缀，避免不同结构互相覆盖",
     r"moe_suffix = '_moe' if lm_config\.use_moe else ''", ALL3),
    ("checkpoint_call", "保存边界必须落一份可续训断点",
     r"lm_checkpoint\(", ALL3),
    ("checkpoint_carries_scaler", "断点里必须带 scaler（fp16 续训不重新累积）",
     r"lm_checkpoint\([\s\S]*?scaler=scaler[\s\S]*?\)", ALL3),
    ("eval_then_train_restore", "保存前后切 eval 再切回 train",
     r"model\.eval\(\)[\s\S]*?model\.train\(\)", ALL3),
    ("half_cpu_inference_save", "推理权重存 half + cpu（体积与可移植性）",
     r"v\.half\(\)\.cpu\(\)", TWO_FULL),
    ("seed_arg", "有 --seed 参数（固定 42 的脚本不算）",
     r'add_argument\([\'"]--seed[\'"]', TWO_FULL),
    ("compile_switch", "torch.compile 开关",
     r"if args\.use_compile == 1:[\s\S]*?torch\.compile\(model\)", TWO_FULL),
    ("ddp_wrap", "DDP 包装（在 compile 之后）",
     r"DistributedDataParallel\(model, device_ids=\[local_rank\]\)", ALL3),
    ("process_group_cleanup", "训练结束清理进程组",
     r"dist\.destroy_process_group\(\)", ALL3),
]


def read_sources(root: Path):
    missing = [p for p in SCRIPTS if not (root / p).is_file()]
    if missing:
        raise SystemExit(f"[isomorphism] 缺脚本，无法对账：{missing}")
    return {p: (root / p).read_text(encoding="utf-8") for p in SCRIPTS}


def audit(root: Path = ROOT) -> dict:
    """逐项对账：actual 与 FEATURES 里声明的期望集不一致就算失败。"""
    sources = read_sources(root)
    rows, failed = [], []
    for fid, desc, pattern, expected in FEATURES:
        row = {"id": fid, "desc": desc, "expected": list(expected), "actual": {}, "ok": True}
        for path in SCRIPTS:
            hit = bool(re.search(pattern, sources[path]))
            row["actual"][SHORT[path]] = hit
            want = path in expected
            if hit != want:
                row["ok"] = False
                failed.append(f"{fid} @ {SHORT[path]}：期望 {'有' if want else '无'}，实际 {'有' if hit else '无'}")
        rows.append(row)
    return {"scripts": [SHORT[p] for p in SCRIPTS], "features": len(FEATURES),
            "checks": len(FEATURES) * len(SCRIPTS), "failed": failed, "rows": rows}


def render(result: dict) -> str:
    head = f"{'特征':30s} " + " ".join(f"{s:9s}" for s in result["scripts"]) + "  期望"
    lines = ["== 训练入口脚本同构对账 ==", head, "-" * len(head)]
    for row in result["rows"]:
        cells = " ".join(f"{'✔' if row['actual'][s] else '·':9s}" for s in result["scripts"])
        want = ",".join(SHORT[p] for p in row["expected"]) or "(都不该有)"
        lines.append(f"{row['id']:30s} {cells}  {want}")
    lines.append("")
    lines.append(f"checks passed: {result['checks'] - len(result['failed'])}, failed: {len(result['failed'])}")
    if result["failed"]:
        lines.append("这些项与期望不符（要么脚本漂移了，要么改了骨架却没更新 hl_checks/check_script_isomorphism.py）：")
        lines += [f"  - {f}" for f in result["failed"]]
    else:
        lines.append(f"对账 OK：{len(result['scripts'])} 个脚本 × {result['features']} 个骨架特征全部符合声明的期望")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="训练入口脚本同构对账（纯静态，毫秒级）")
    ap.add_argument("--root", default=str(ROOT), help="仓库根（默认本文件所在仓库）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    result = audit(Path(args.root))
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result))
    return 0 if not result["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
