"""两个全参入口脚本的 `__main__` 冒烟：`train_pretrain` / `train_full_sft`（不真读数据、不真编译）。

为什么补这块：这两个脚本各 200+ 行，其中一半在 `__main__` 的顶层流程，覆盖率一直停在 37%——
`test_train_epoch_contract` 只盖到了 `train_epoch` 函数体。而顶层流程里恰好是「配错了也照跑」的东西：

    保存产物 → 只存 `half().cpu()` 的推理权重；忘了 half 就是 2 倍体积，忘了剥 DDP/compile 包装就是一堆前缀名
    断点内容 → optimizer / scaler / epoch / step 少一个，续训就不是「原样续」（fp16 尤其要 scaler）
    续训边界 → step 必须变成「跳过前 N 个 step」，而且 iters 分母要含 skip，否则 LR 调度与 ETA 全错位
    种子     → `setup_seed(seed + epoch)` 每轮重设 + `randperm` 定数据顺序；漏了就没有复现性

做法与 `test_train_lora_entry_contract` 一致：`runpy` 以 `__main__` 身份真跑脚本，
只把外部依赖换掉——`init_model`（要真权重）、`init_distributed_mode`（要 NCCL）、
`lm_checkpoint`（会写 `../checkpoints`）、数据集类（要真 jsonl 与真分词）。
`apply` 之后的一切（GradScaler / 优化器 / DataLoader / `SkipBatchSampler` / `torch.save` / 日志）都是真的。
`torch.compile` 在「开关契约」那条里打成桩，避免为一条断言付一次真编译的时间。
"""
import importlib
import io
import os
import runpy
import sys
import tempfile
from contextlib import redirect_stdout
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOKENIZER_DIR = os.path.join(REPO, "model")
SEQ = 16
N_SAMPLES = 4
MODULES = {
    "trainer.train_pretrain": ("trainer/train_pretrain.py", "PretrainDataset", "pretrain"),
    "trainer.train_full_sft": ("trainer/train_full_sft.py", "SFTDataset", "full_sft"),
}


class FakeDataset:
    """4 条固定样本：形状和 dtype 对得上模型就够，数据语义由别的契约负责。"""

    def __init__(self, path, tokenizer, max_length=1024, **_):
        self.max_length = max_length
        self.tokenizer = tokenizer

    def __len__(self):
        return N_SAMPLES

    def __getitem__(self, index):
        g = torch.Generator().manual_seed(index)
        ids = torch.randint(3, 512, (SEQ,), generator=g)
        labels = ids.clone()
        labels[:4] = -100
        return ids, labels


def _small_model():
    torch.manual_seed(0)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=512, max_position_embeddings=256, dropout=0.0, flash_attn=False)
    return MiniMindForCausalLM(cfg)


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOKENIZER_DIR)


def run_entry(monkeypatch, tok, module_name, *, argv=(), resume=None, moe=0, compile_flag=0, seed=None,
              stub_compile=False):
    """以 `__main__` 身份真跑一遍脚本，返回证据（产物目录、断点参数、参数快照、日志）。"""
    script, dataset_attr, save_weight = MODULES[module_name]
    tu = importlib.import_module("trainer.trainer_utils")
    lm_dataset = importlib.import_module("dataset.lm_dataset")
    save_dir = tempfile.mkdtemp()
    record = SimpleNamespace(saved=None, model=None, before=None, after=None, out="", compiled=False)

    def fake_init_model(cfg, from_weight, device="cpu", **_):
        model = _small_model().to(device)
        record.model = model
        record.before = [p.detach().clone() for p in model.parameters()]
        return model, tok

    def fake_checkpoint(cfg, **kwargs):
        record.saved = {"cfg": cfg, **kwargs}
        return resume

    monkeypatch.setattr(tu, "init_model", fake_init_model)
    monkeypatch.setattr(tu, "init_distributed_mode", lambda: 0)
    monkeypatch.setattr(tu, "lm_checkpoint", fake_checkpoint)
    monkeypatch.setattr(lm_dataset, dataset_attr, FakeDataset)
    if stub_compile:
        real_compile = torch.compile

        def fake_compile(model, **kw):
            record.compiled = True
            return model

        monkeypatch.setattr(torch, "compile", fake_compile)
        assert real_compile is not None  # 说明桩只是替代，不是「本来就没有 compile」
    cli = ["--save_dir", save_dir, "--device", "cpu", "--epochs", "1", "--batch_size", "2",
           "--max_seq_len", str(SEQ), "--log_interval", "1", "--save_interval", "1", "--num_workers", "0",
           "--hidden_size", "64", "--num_hidden_layers", "2", "--use_moe", str(moe),
           "--use_compile", str(compile_flag)]
    if seed is not None:
        cli += ["--seed", str(seed)]
    monkeypatch.setattr(sys, "argv", [os.path.basename(script), *cli, *argv])
    buf = io.StringIO()
    with redirect_stdout(buf):
        runpy.run_path(os.path.join(REPO, script), run_name="__main__")
    record.out = buf.getvalue()
    record.after = [p.detach().clone() for p in record.model.parameters()]
    record.save_dir = save_dir
    record.save_weight = save_weight
    record.changed = sum(0 if torch.equal(b, a) else 1 for b, a in zip(record.before, record.after))
    record.finite = all(torch.isfinite(p).all() for p in record.model.parameters())
    return record


@pytest.mark.parametrize("module_name", list(MODULES))
def test_entry_trains_and_saves_inference_weights(monkeypatch, tok, module_name):
    """整条流程跑完：参数真变、值有限、产物是 half+cpu 的推理权重、断点带齐训练状态。"""
    rec = run_entry(monkeypatch, tok, module_name)
    assert rec.changed > 0, f"{module_name} 跑完参数一个都没变"
    assert rec.finite, f"{module_name} 训练后出现 nan/inf"

    path = os.path.join(rec.save_dir, f"{rec.save_weight}_64.pth")
    assert os.path.exists(path), f"{module_name} 没落产物：{sorted(os.listdir(rec.save_dir))}"
    weights = torch.load(path, map_location="cpu")
    assert weights, "产物是空的"
    assert all(v.dtype == torch.float16 for v in weights.values()), \
        f"{module_name} 产物不是 half 精度（推理侧体积翻倍）：{[str(v.dtype) for v in weights.values()][:3]}"
    assert all(v.device.type == "cpu" for v in weights.values()), "产物没搬到 cpu"

    saved = rec.saved
    for field in ("model", "optimizer", "scaler", "epoch", "step"):
        assert saved.get(field) is not None, f"{module_name} 断点缺 {field}"
    assert saved["save_dir"] == "../checkpoints", f"断点目录变了：{saved['save_dir']}"
    assert saved["weight"] == rec.save_weight, f"断点前缀与产物前缀不一致：{saved['weight']}"


@pytest.mark.parametrize("module_name", list(MODULES))
def test_entry_moe_suffix_and_compile_switch(monkeypatch, tok, module_name):
    """`use_moe=1` 产物名带 `_moe`（避免不同结构互相覆盖）；`use_compile=1` 开关真的接上了。"""
    rec = run_entry(monkeypatch, tok, module_name, moe=1, compile_flag=1, stub_compile=True)
    assert rec.compiled, "use_compile=1 没有调用 torch.compile"
    assert "torch.compile enabled" in rec.out, "compile 开关没有留日志"
    assert os.path.exists(os.path.join(rec.save_dir, f"{rec.save_weight}_64_moe.pth")), \
        f"MoE 产物名没带后缀：{sorted(os.listdir(rec.save_dir))}"


@pytest.mark.parametrize("module_name", list(MODULES))
def test_entry_resume_skips_done_steps_and_keeps_the_denominator(monkeypatch, tok, module_name):
    """续训：日志要报「跳过前1个step」，且 iters 分母含 skip（否则 LR 曲线与 ETA 都错位）。

    两个脚本各有一条同样的续训分支，必须分别钉住——第一次只测了 full_sft，
    预训练那条的 `len(loader) + skip` 被改成 `len(loader)` 时全套用例仍是绿的（变异 M10 漏网）。
    """
    first = run_entry(monkeypatch, tok, module_name)
    # 断点里的 model 是**含包装**的完整状态（strict 加载），所以直接用第一跑的真实 state_dict
    ckp = {"model": {k: v.detach().clone() for k, v in first.model.state_dict().items()},
           "optimizer": first.saved["optimizer"].state_dict(),
           "scaler": None, "epoch": 0, "step": 1, "wandb_id": None}
    out = run_entry(monkeypatch, tok, module_name, resume=ckp,
                    argv=("--from_resume", "1")).out.replace(" ", "")
    assert "跳过前1个step" in out, f"续训没按断点跳过：{out[-160:]!r}"
    # 4 条样本 / batch 2 = 2 个批次，跳过 1 个后只剩 1 个，但分母必须是 1+1=2
    assert "(2/2)" in out, f"iters 分母没把 skip 加回去：{out[-160:]!r}"


def test_entry_same_seed_is_reproducible(monkeypatch, tok):
    """`--seed` 必须真的决定数据顺序：同一 seed 两跑逐位相同，换 seed 就不同。"""
    a = run_entry(monkeypatch, tok, "trainer.train_full_sft", seed=7)
    b = run_entry(monkeypatch, tok, "trainer.train_full_sft", seed=7)
    c = run_entry(monkeypatch, tok, "trainer.train_full_sft", seed=11)
    same_ab = all(torch.equal(x, y) for x, y in zip(a.after, b.after))
    assert same_ab, "同 seed 两次结果不同，可复现性没了"
    diff_ac = any(not torch.equal(x, y) for x, y in zip(a.after, c.after))
    assert diff_ac, "换 seed 结果完全一样，说明 seed 没进数据顺序"
