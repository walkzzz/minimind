"""蒸馏入口脚本的训练循环：学生要学，老师不能动，损失的两个分量要能分开读。

这条路径最贵的性质有三条，都不是「跑通」能证明的：
    1. 教师必须 `eval()` + `requires_grad_(False)` —— 老师被更新了，KL 项就失去基准，而且不报错；
    2. CE 是按**有效 token 数**归一化的（`sum(ce*mask)/(sum(mask)+1e-8)`），不是按序列长度；
       全 `-100` 的批次必须仍然有限（分母靠 1e-8），否则 nan 会静默进梯度；
    3. 教师词表比学生大时，教师 logits 要按学生词表裁掉尾巴才能算 KL。

边界：`iters=5` 而实际只有 2 个批次 → 不落保存分支。
"""
import importlib
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

SEQ = 16
BATCH = 2
STUDENT_VOCAB = 512


def build(vocab_size=STUDENT_VOCAB):
    torch.manual_seed(0)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=vocab_size, max_position_embeddings=256, dropout=0.0, flash_attn=False)
    return MiniMindForCausalLM(cfg), cfg


def loader(pad_ratio=0.5, vocab_size=STUDENT_VOCAB, n_batches=2):
    """假批次：前半是 -100（指令/填充段），后半是真实标签。"""
    g = torch.Generator().manual_seed(0)
    out = []
    cut = int(SEQ * pad_ratio)
    for _ in range(n_batches):
        ids = torch.randint(3, vocab_size, (BATCH, SEQ), generator=g)
        labels = ids.clone()
        labels[:, :cut] = -100
        out.append((ids, labels))
    return out


def run(teacher_vocab=None, teacher=True, alpha=0.5, pad_ratio=0.5, bump_teacher=True):
    mod = importlib.import_module("trainer.train_distillation")
    student, cfg = build()
    teacher_model = None
    if teacher:
        teacher_model, _ = build(teacher_vocab or STUDENT_VOCAB)
        if bump_teacher:
            # 关键前提：教师与学生若权重完全相同，logits 逐位相等 → KL 恒为 0，
            # 用例就变成空转（第一版就是这么错的）。这里给教师加微小扰动，让 KL 有真值可判。
            torch.manual_seed(7)
            with torch.no_grad():
                for p in teacher_model.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
    student.train()
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)

    args = SimpleNamespace(device="cpu", epochs=1, learning_rate=1e-3, warmup_ratio=0.0,
                           accumulation_steps=1, grad_clip=1.0, log_interval=1, save_interval=999,
                           save_dir=tempfile.mkdtemp(), save_weight="smoke")
    mod.args, mod.model, mod.optimizer = args, student, opt
    mod.scaler, mod.autocast_ctx = torch.cuda.amp.GradScaler(enabled=False), nullcontext()

    before_student = [p.detach().clone() for p in student.parameters()]
    before_teacher = None if teacher_model is None else [p.detach().clone() for p in teacher_model.parameters()]
    mod.train_epoch(0, loader(pad_ratio), 5, teacher_model, cfg, 0, None, alpha, 1.0)

    changed_student = sum(0 if torch.equal(b, p) else 1
                          for b, p in zip(before_student, [q.detach() for q in student.parameters()]))
    changed_teacher = 0 if teacher_model is None else sum(
        0 if torch.equal(b, p) else 1
        for b, p in zip(before_teacher, [q.detach() for q in teacher_model.parameters()]))
    return {"student_changed": changed_student, "teacher_changed": changed_teacher,
            "params": list(student.parameters()), "lr": opt.param_groups[0]["lr"]}


def test_student_moves_teacher_frozen(capsys):
    """学生必须变，教师必须一动不动，日志里 distill/ce/aux 三个分量都在。"""
    res = run()
    out = capsys.readouterr().out
    assert res["student_changed"] > 0, "蒸馏跑完学生一个参数都没变"
    assert res["teacher_changed"] == 0, f"教师有 {res['teacher_changed']} 个张量被更新，eval/no_grad 没生效"
    assert all(torch.isfinite(p).all() for p in res["params"]), "蒸馏后学生出现 nan/inf 参数"
    assert res["lr"] > 0, "LR 调度没有把学习率写进 optimizer"
    for field in ("Epoch:[1/1]", "ce:", "aux_loss:", "distill:", "learning_rate:"):
        assert field in out, f"蒸馏日志缺字段 {field}"


def test_distill_term_positive_with_teacher(capsys):
    """有教师时 KL 项必须真的算出来（>0），不然 alpha 加权等于白算。"""
    run(alpha=0.5)
    out = capsys.readouterr().out
    value = float(out.split("distill:")[1].split(",")[0])
    assert value > 0, f"有教师却算出 distill={value}，KL 项可能被短路成 0"


def test_teacher_with_larger_vocab_is_trimmed(capsys):
    """教师词表 640 > 学生 512：教师 logits 必须按学生词表裁剪后也能算完，且日志正常。"""
    res = run(teacher_vocab=640)
    out = capsys.readouterr().out
    assert res["student_changed"] > 0
    assert "distill:" in out
    assert "Traceback" not in out


def test_all_masked_batch_stays_finite(capsys):
    """整批标签都是 -100：按有效 token 数归一化的分母靠 1e-8，不许算出 nan。"""
    res = run(pad_ratio=1.0, alpha=1.0)
    out = capsys.readouterr().out
    params = res["params"]
    assert all(torch.isfinite(p).all() for p in params), "全掩码批次把 nan 写进了参数"
    assert "nan" not in out.lower().replace("nan%", ""), "日志里出现 nan"


def test_without_teacher_falls_back_to_sft(capsys):
    """teacher=None 时蒸馏项必须恒为 0，alpha=1 即退化成纯 SFT。"""
    res = run(teacher=False, alpha=1.0)
    out = capsys.readouterr().out
    assert res["student_changed"] > 0
    value = float(out.split("distill:")[1].split(",")[0])
    assert value == 0.0, f"没有教师但 distill={value}，退化路径没走对"
