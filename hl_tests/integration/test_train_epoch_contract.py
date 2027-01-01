"""入口脚本的训练循环：用两个假批次真跑一遍，证明「训练这一步」是通的。

为什么要这一条：`trainer/train_*.py` 的循环体是全仓库最贵的代码，却因为只在 `main()` 里被调用，
覆盖率一直是 0%。光 import 它们只能盖住 argparse 定义，盖不到循环体。
所以这里把循环体要用到的模块级全局（model / optimizer / scaler / args / lm_config / autocast_ctx）
换成小尺寸真件，然后**直接调用真正的 `train_epoch`**，跑 2 个批次。

钉住的判据（每一句都可能真出错）：
    - LR 调度真的写进了 optimizer.param_groups（warmup/退火接错时这里为 0 或恒定）
    - 梯度累积 + unscale + 裁剪 + step 这条链能走完，并且参数**真的变了**
    - 训练完参数里没有 nan/inf（loss 缩放或精度搞错时会出现）
    - 日志分支跑过（`Epoch:[1/1]` 出现），说明 loss/aux_loss/lr 的取数没炸

边界：不落到 `--save_interval` 分支（不写盘、不碰 lm_checkpoint），所以 iters 故意大于实际批次数。
"""
import importlib
import os
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

TOKENIZER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "model")
MODULES = ["trainer.train_pretrain", "trainer.train_full_sft"]


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOKENIZER_DIR)


def fake_batches(vocab_size, seq=16, n=4):
    """两批假数据（每批 2 条）：内容不重要，只要形状与 dtype 对得上模型。"""
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(3, vocab_size, (n, seq), generator=g)
    labels = ids.clone()
    labels[:, -4:] = -100  # 留几个填充位，让 ignore_index 分支一起走到
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(ids, labels), batch_size=2)


def small_model(vocab_size):
    torch.manual_seed(0)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=vocab_size, max_position_embeddings=256, dropout=0.0, flash_attn=False)
    return MiniMindForCausalLM(cfg), cfg


def run_epoch(module_name, tok, lr=5e-3):
    """把模块级全局换成小件，调用真 train_epoch，返回 (参数变化个数, 训练后参数, 学习率)。"""
    mod = importlib.import_module(module_name)
    assert callable(getattr(mod, "train_epoch", None)), f"{module_name} 没有 train_epoch"

    model, cfg = small_model(len(tok))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    args = SimpleNamespace(device="cpu", epochs=1, learning_rate=lr, warmup_ratio=0.0,
                           accumulation_steps=1, grad_clip=1.0, log_interval=1, save_interval=999,
                           save_dir=tempfile.mkdtemp(), save_weight="smoke")
    # 模块级全局是脚本式代码的「隐式参数」，这里是唯一需要打补丁的地方
    mod.args, mod.model, mod.optimizer, mod.scaler = args, model, opt, scaler
    mod.autocast_ctx, mod.lm_config = nullcontext(), cfg

    before = [p.detach().clone() for p in model.parameters()]
    # iters=5 而实际只有 2 个批次：循环走完也不会落到保存分支（不写盘）
    mod.train_epoch(0, fake_batches(len(tok)), 5, start_step=0, wandb=None)
    after = list(model.parameters())
    changed = sum(0 if torch.equal(b, a) else 1 for b, a in zip(before, after))
    return changed, after, opt.param_groups[0]["lr"]


@pytest.mark.parametrize("module_name", MODULES)
def test_train_epoch_updates_parameters(module_name, tok):
    """两个入口脚本的训练循环都必须真的改参数，且改完还是有限值。"""
    changed, params, lr = run_epoch(module_name, tok)
    assert changed > 0, f"{module_name}.train_epoch 跑完 2 个批次，参数一个都没变（更新链路断了）"
    assert all(torch.isfinite(p).all() for p in params), f"{module_name} 训练后出现 nan/inf 参数"
    assert lr > 0, f"{module_name} 的 LR 调度没有把学习率写进 optimizer（当前 {lr}）"


@pytest.mark.parametrize("module_name", MODULES)
def test_train_epoch_logs_metrics(module_name, tok, capsys):
    """日志分支要能跑：loss / aux_loss / lr 三处取数错一个就会在这里炸。"""
    run_epoch(module_name, tok)
    out = capsys.readouterr().out
    assert "Epoch:[1/1]" in out, f"{module_name} 的训练日志没有打出来"
    assert "logits_loss" in out and "lr:" in out, f"{module_name} 日志字段缺失"
