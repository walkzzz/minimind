"""「训练入口脚本同构对账」这条门禁自己的契约。

为什么它也需要被钉住：对账器最危险的失效方式是**变成永远绿**——正则写歪了、锚点被删了、
或者把某个特征从期望集里悄悄拿掉，它就会「对账 OK」却什么都不检查（和一条永远通过的门禁一样坏）。

所以钉三件事：
    1. 真仓库上必须 `failed: 0`，且核对项数 == 特征数 × 脚本数（不多不少，防止某个特征被静默跳过）；
    2. 在**临时目录里**把 pretrain 的 `len(loader) + skip` 改成 `len(loader)`（上一轮漏网的真缺陷），
       对账器必须点名这一项——证明它不是永远绿；
    3. 「允许的差异」必须显式声明：lora 不跑 `torch.compile`、不存 half 权重、没有 `--seed`。
       谁哪天把 lora 也改成编译/存 half，这里会先红，逼人回来改声明（而不是让差异悄悄长出来）。
"""
import importlib
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MOD = importlib.import_module("hl_checks.check_script_isomorphism")


def test_audit_passes_on_this_repo():
    """真仓库对账必须零失败，且核对项数正好是「特征 × 脚本」。"""
    result = MOD.audit(ROOT)
    assert result["failed"] == [], f"对账失败项：{result['failed']}"
    assert result["checks"] == result["features"] * len(result["scripts"]), \
        f"核对项数 {result['checks']} ≠ {result['features']} 特征 × {len(result['scripts'])} 脚本"
    assert result["checks"] >= 45, f"对账项太少（{result['checks']}），覆盖不到三份拷贝的公共骨架"
    assert len(result["rows"]) == result["features"], "有特征没进对账表（会被静默跳过）"


def test_audit_catches_single_script_drift(tmp_path):
    """三份拷贝里坏一份：对账器必须点名脚本与特征，而不是整体绿灯。"""
    for rel in MOD.SCRIPTS:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    victim = tmp_path / "trainer/train_pretrain.py"
    text = victim.read_text(encoding="utf-8")
    assert "len(loader) + skip" in text
    victim.write_text(text.replace("len(loader) + skip", "len(loader)", 1), encoding="utf-8")

    result = MOD.audit(tmp_path)
    assert result["failed"], "只改了一份脚本，对账器居然全绿——这条门禁等于没有"
    assert any("iters_includes_skip" in f and "pretrain" in f for f in result["failed"]), \
        f"没有点名 iters_includes_skip @ pretrain：{result['failed']}"
    # 只有这一项该红：另两份脚本没动，别把噪声也算成失败
    assert len(result["failed"]) == 1, f"失败项多于预期：{result['failed']}"


def test_allowed_differences_are_declared_explicitly():
    """lora 的三处结构性差异必须是「声明过的」，不是「碰巧没写」。"""
    by_id = {fid: expected for fid, _, _, expected in MOD.FEATURES}
    lora = "trainer/train_lora.py"
    for fid in ("compile_switch", "half_cpu_inference_save", "seed_arg"):
        assert lora not in by_id[fid], f"{fid} 把 lora 也算进期望集了，但它本就不该有"
    for fid in ("iters_includes_skip", "skip_log", "checkpoint_carries_scaler"):
        assert lora in by_id[fid], f"{fid} 漏了 lora——续训与断点三份拷贝都有，不能只核两份"


@pytest.mark.parametrize("fid,pattern", [(f[0], f[2]) for f in MOD.FEATURES])
def test_every_declared_feature_really_matches_some_script(fid, pattern):
    """声明的正则至少要在某个脚本里命中一次，否则它是死条目（永远「期望无」）。"""
    hits = [p for p in MOD.SCRIPTS if MOD.re.search(pattern, (ROOT / p).read_text(encoding="utf-8"))]
    assert hits, f"{fid} 的正则一个脚本都匹配不到，声明的特征名存实亡"
