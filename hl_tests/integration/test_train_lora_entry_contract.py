"""入口脚本冒烟：`trainer/train_lora.py` 的 `__main__` 主体（不真起训练、不真读数据）。

为什么值得写：这个脚本 142 行里 **92 行在 `__main__` 的顶层流程**，只在命令行里被调用，
普通用例连 import 都盖不到它们。而这段流程里有三处「配错了也不报错、但训练结果全错」的地方：

    保存边界  → save_lora 只挑 `xxx.lora.` 前缀的键；把整模型写进去 = 产物 500MB 且推理侧读不进去
    冻结边界  → 非 lora 参数必须 requires_grad=False；漏一个，显存只省了个寂寞
    compile   → 旁路是 monkey-patch forward，与 torch.compile 不兼容，必须自动关掉

做法不是「跑通就行」，而是用 `runpy` 以 `__main__` 身份真执行脚本，只把四个**外部依赖**换掉：
    `init_model`（要真权重）→ 换小模型 + 真 tokenizer
    `init_distributed_mode`（要 NCCL）→ 返回 0
    `lm_checkpoint`（会写 ../checkpoints）→ 换记录器，把参数抓下来断言
    `SFTDataset`（要真 jsonl 与真分词）→ 换 4 条固定张量
其余全是真的：apply_lora / save_lora / GradScaler / 优化器 / DataLoader / SkipBatchSampler / 日志。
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
SCRIPT = os.path.join(REPO, "trainer", "train_lora.py")
TOKENIZER_DIR = os.path.join(REPO, "model")
SEQ = 16
N_SAMPLES = 4


class FakeSFTDataset:
    """4 条固定样本：形状与 dtype 对得上模型就够，语义由 `test_sft_supervision` 负责。"""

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


def run_entry(monkeypatch, tok, *, argv=(), resume=None, moe=0, compile_flag=0):
    """以 `__main__` 身份真跑一遍脚本，返回它留下的证据（产物路径、断点参数、参数变化）。"""
    tu = importlib.import_module("trainer.trainer_utils")
    lm_dataset = importlib.import_module("dataset.lm_dataset")
    save_dir = tempfile.mkdtemp()
    record = SimpleNamespace(saved=None, model=None, before=None, after=None, out="", opt_params=None)

    def fake_init_model(cfg, from_weight, device="cpu", **_):
        model = _small_model()
        p = "model"
        instantiated = model
        instantiated.to(device)
        assert p  # 保持 from_weight 未被使用：本用例不加载真实权重
        return instantiated, tok

    def fake_checkpoint(cfg, **kwargs):
        record.saved = {"cfg": cfg, **kwargs}
        if resume is None:
            return None
        return resume

    # 抓住优化器实际收到的参数：只挂旁路 vs 挂全参，权重最后可能一样，但显存开销差一个量级
    real_adamw = torch.optim.AdamW

    def spy_adamw(params, **kwargs):
        record.opt_params = list(params)
        return real_adamw(record.opt_params, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", spy_adamw)
    monkeypatch.setattr(tu, "init_model", fake_init_model)
    monkeypatch.setattr(tu, "init_distributed_mode", lambda: 0)
    monkeypatch.setattr(tu, "lm_checkpoint", fake_checkpoint)
    monkeypatch.setattr(lm_dataset, "SFTDataset", FakeSFTDataset)
    # 抓住 apply_lora 之后的模型快照：脚本里 model 是局部变量，事后拿不到，只能在执行期记录
    lora_lib = importlib.import_module("model.model_lora")
    real_apply_lora = lora_lib.apply_lora

    def spy_apply_lora(model, **kwargs):
        real_apply_lora(model, **kwargs)
        record.model = model
        record.before = [p.detach().clone() for p in model.parameters()]

    monkeypatch.setattr(lora_lib, "apply_lora", spy_apply_lora)
    monkeypatch.setattr(sys, "argv", ["train_lora.py", "--save_dir", save_dir, "--device", "cpu",
                                      "--epochs", "1", "--batch_size", "2", "--max_seq_len", str(SEQ),
                                      "--log_interval", "1", "--save_interval", "1", "--num_workers", "0",
                                      "--hidden_size", "64", "--num_hidden_layers", "2",
                                      "--use_moe", str(moe), "--use_compile", str(compile_flag), *argv])
    buf = io.StringIO()
    with redirect_stdout(buf):
        runpy.run_path(SCRIPT, run_name="__main__")
    record.out = buf.getvalue()
    if record.model is not None:
        record.after = [p.detach().clone() for p in record.model.parameters()]
    record.save_dir = save_dir
    return record


def changed_flags(record):
    """按名字区分「旁路变了」和「主干变了」，这是 LoRA 唯一真正要保证的事。"""
    name_by_param = {id(p): n for n, p in record.model.named_parameters()}
    lora_changed = frozen_changed = 0
    for name, before, after in zip([name_by_param[id(p)] for p in record.model.parameters()],
                                   record.before, record.after):
        same = torch.equal(before, after)
        if "lora" in name:
            lora_changed += 0 if same else 1
        else:
            frozen_changed += 0 if same else 1
    return lora_changed, frozen_changed


@pytest.fixture(scope="module")
def base_run(request, tok):
    """基础跑：save_interval=1 → 保存边界一定会落，产物与断点参数都抓得住。"""
    mp = pytest.MonkeyPatch()
    try:
        rec = run_entry(mp, tok)
    finally:
        mp.undo()
    return rec


def test_entry_freezes_backbone_and_writes_lora_only(base_run):
    """整条 `__main__` 流程跑完：主干一动不动、旁路真的变了、产物里只有旁路权重。"""
    out = base_run.out
    lora_changed, frozen_changed = changed_flags(base_run)
    assert lora_changed > 0, "旁路一个参数都没变，梯度没回传到 lora"
    assert frozen_changed == 0, f"主干有 {frozen_changed} 个张量被训练，「只训旁路」的结论是假的"

    # 冻结的是「requires_grad」而不是「权重恰好没变」：漏冻会为全部主干参数分配梯度缓冲
    named = dict(base_run.model.named_parameters())
    lora_names = [n for n in named if "lora" in n]
    assert lora_names, "模型里没有 lora 参数，前提不成立"
    assert all(named[n].requires_grad for n in lora_names), "有旁路参数被冻住了，根本训不到"
    assert not any(named[n].requires_grad for n in named if n not in lora_names), \
        f"有主干参数没冻：{[n for n in named if n not in lora_names and named[n].requires_grad][:3]}"

    # 优化器只能收旁路参数：收全参的话，冻结参数也会被分配优化器状态（显存全赔回去）
    opt_ids, lora_ids = {id(p) for p in base_run.opt_params}, {id(named[n]) for n in lora_names}
    assert opt_ids == lora_ids, f"优化器收了 {len(opt_ids - lora_ids)} 个非 LoRA 参数"
    assert base_run.model.training, "保存边界把 model 切到 eval 后没切回 train"

    assert "LoRA 参数量" in out and "LoRA 参数占比" in out, "参数统计日志缺字段"
    weight = base_run.saved["weight"]
    path = os.path.join(base_run.save_dir, f"{weight}_64.pth")
    assert os.path.exists(path), f"没落 LoRA 产物：{sorted(os.listdir(base_run.save_dir))}"
    keys = list(torch.load(path, map_location="cpu").keys())
    assert keys, "产物是空的"
    assert all("lora" in k for k in keys), f"产物里混进了主干权重：{ [k for k in keys if 'lora' not in k][:3] }"


def test_entry_checkpoints_with_training_state(base_run):
    """断点必须带 optimizer / scaler / epoch / step —— 少一个，续训就不是「原样续」。"""
    saved = base_run.saved
    for field in ("model", "optimizer", "epoch", "step", "save_dir"):
        assert saved.get(field) is not None, f"断点缺 {field}"
    assert "scaler" in saved, "断点没把 scaler 交出去（fp16 续训会从 0 重新累积）"
    assert saved["save_dir"] == "../checkpoints", f"断点目录变了：{saved['save_dir']}"


def test_entry_moe_suffix_and_compile_switch(monkeypatch, tok):
    """`use_moe=1` 时产物名带 `_moe`；`use_compile=1` 必须被自动关掉并留下日志。"""
    rec = run_entry(monkeypatch, tok, moe=1, compile_flag=1)
    out = rec.out
    assert "torch.compile" in out, "use_compile 没被自动关闭（旁路是 monkey-patch，compile 抓不到）"
    weight = rec.saved["weight"]
    assert os.path.exists(os.path.join(rec.save_dir, f"{weight}_64_moe.pth")), \
        f"MoE 产物名没带后缀：{sorted(os.listdir(rec.save_dir))}"


def test_entry_resume_starts_from_saved_step(monkeypatch, tok):
    """给一个真断点 → 起始 step 必须生效（日志要打出「跳过前 N 个 step」）。"""
    mp = pytest.MonkeyPatch()
    try:
        first = run_entry(mp, tok)
    finally:
        mp.undo()
    ckp = {"model": {}, "optimizer": first.saved["optimizer"].state_dict(),
           "epoch": 0, "step": 1, "scaler": None, "wandb_id": None}
    out = run_entry(monkeypatch, tok, resume=ckp, argv=("--from_resume", "1")).out
    assert "跳过前1个step" in out.replace(" ", ""), f"续训没按断点跳过，日志：{out[-200:]!r}"
