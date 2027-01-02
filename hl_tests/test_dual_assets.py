"""资产仓库（`hl_checks/dual_assets.py`）的契约：状态不许跳、账不许手改、判据只认退出码。

这层账面是为了回答一个问题：「这个契约到底还算不算有效资产？」如果账面可以随便写，
它就只是又一份会腐烂的文档。所以钉四类：

    1. **磁盘与账本必须双向一致**：多登记一个不存在的资产、或新增文件不入账，都得报出来。
    2. **三态不许跳**：`draft` 只跑一次绿就变 `trial`（不算已验证），要 `formal` 必须连续 3 次全绿
       且用例数 ≥3；把 state 直接手改成 `formal`，`check()` 必须报红。
    3. **判据只认 pytest 退出码**：故意造一个会失败的用例，`evaluate()` 记下来的必须是红，
       而 `passed == total` 与 `exit == 0` 必须自洽——手改其中一半，`check()` 红。
    4. **回滚是默认动作**：转正前的快照要能真的把资产退回去（state / runs 都回到快照那一刻）。

放置说明：不做子进程的那几条用 `tmp_path`；**要真跑 pytest 的那条必须把临时仓库建在仓库内**
（`.dual/_probe`）——本机沙箱里 cwd 落在 `%TEMP%` 时 pytest 会被外部插件干扰
（ERROR collecting test session / FileNotFoundError 指向别的临时盒子），与本次被测逻辑无关。
"""
import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hl_checks"))

import dual_assets as D  # 需要先插 sys.path（这是仓库自己的门禁脚本）


def write_contract(dir_path: Path, spec: dict) -> Path:
    """在给定目录下造 `hl_tests/integration/<name>`，spec = {文件名: 用例数}。"""
    (dir_path / "hl_tests/integration").mkdir(parents=True, exist_ok=True)
    for name, n in spec.items():
        body = "".join(f"def test_{name.removesuffix('.py')}_{i}():\n    assert True\n" for i in range(n))
        (dir_path / "hl_tests/integration" / name).write_text(body, encoding="utf-8")
    return dir_path


def patch_map(monkeypatch, names):
    """把 DOMAIN_MAP 换成只含测试用文件名的表（不依赖仓库里真实文件的集合）。"""
    monkeypatch.setattr(D, "DOMAIN_MAP", {n: ("demo", "domain-skill") for n in names})


def write_reg(dir_path: Path, data: dict) -> Path:
    p = dir_path / ".dual/assets.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


def green(n_cases, k=3):
    return [{"at": f"2027-01-0{i + 1}T00:00:00+08:00", "exit": 0, "passed": n_cases,
             "total": n_cases, "seconds": 1.0} for i in range(k)]


@pytest.fixture
def probe_repo():
    """仓库内的临时仓库（真跑子进程用），结束时删掉。"""
    base = ROOT / ".dual/_probe" / uuid.uuid4().hex[:8]
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------- 1. 双向一致
def test_scan_registers_every_contract_file_and_check_is_two_way(tmp_path, monkeypatch):
    dir_path = write_contract(tmp_path, {"test_a_contract.py": 4, "test_b_contract.py": 2})
    patch_map(monkeypatch, ["test_a_contract.py", "test_b_contract.py"])
    reg = tmp_path / ".dual/assets.json"

    r = D.scan(root=dir_path, registry=reg)
    assert r["total"] == 2 and len(r["added"]) == 2, f"两个契约文件应登记为两个 draft：{r}"
    assert D.check(root=dir_path, registry=reg) == [], "刚扫完的账就自相矛盾"

    # 磁盘删掉一个文件 → 账上多出来
    (dir_path / "hl_tests/integration/test_b_contract.py").unlink()
    probs = D.check(root=dir_path, registry=reg)
    assert any("磁盘上没有" in p for p in probs), f"删了文件却没报「账上有磁盘上没有」：{probs}"

    # 新增一个文件但不扫 → 账上少一个
    (dir_path / "hl_tests/integration/test_c_contract.py").write_text(
        "def test_x():\n    assert True\n", encoding="utf-8")
    probs = D.check(root=dir_path, registry=reg)
    assert any("账上没有" in p for p in probs), f"新文件没登记却没报出来：{probs}"


def test_scan_refuses_files_without_a_domain(tmp_path, monkeypatch):
    """没在 DOMAIN_MAP 里登记领域的文件，scan 必须报错——不许「自动认领」成某个领域。"""
    dir_path = write_contract(tmp_path, {"test_unmapped.py": 3})
    patch_map(monkeypatch, [])
    with pytest.raises(SystemExit) as exc:
        D.scan(root=dir_path, registry=tmp_path / ".dual/assets.json")
    assert "拒绝自动认领" in str(exc.value)


# ---------------------------------------------------------------- 2. 三态不许跳
def test_state_machine_needs_three_green_runs_not_a_hand_edit(tmp_path, monkeypatch):
    """手改成 formal 必须被 check 抓；老实攒够 3 次绿才准转正。"""
    dir_path = write_contract(tmp_path, {"test_a_contract.py": 4})
    patch_map(monkeypatch, ["test_a_contract.py"])
    reg = tmp_path / ".dual/assets.json"
    D.scan(root=dir_path, registry=reg)
    aid = "hl_tests__integration__test_a_contract"

    # 手改：只跑过 1 次绿，却自称 formal
    data = json.loads(reg.read_text(encoding="utf-8"))
    data["assets"][aid].update({"state": "formal", "runs": green(4, 1), "admitted_at": None})
    reg.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    probs = D.check(root=dir_path, registry=reg)
    assert any("准入不成立" in p for p in probs), f"只跑过 1 次就自称 formal，没报出来：{probs}"
    assert any("admitted_at" in p for p in probs), "formal 却没 admitted_at，也没报出来"

    # 如实攒 2 次：还不该转正
    data["assets"][aid].update({"state": "trial", "runs": green(4, 2), "admitted_at": None})
    reg.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    ok, why = D.admit_ready(data["assets"][aid])
    assert not ok and "只跑过 2 次" in why, f"2 次绿就被判达标：{why}"
    r = D.admit(root=dir_path, registry=reg)
    assert r["promoted"] == [], "只跑了 2 次不该有任何东西转正"

    # 攒够 3 次 → 转正，并留下快照
    data["assets"][aid]["runs"] = green(4, 3)
    reg.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    r = D.admit(root=dir_path, registry=reg)
    assert r["promoted"] == [aid], f"3 次全绿应转正：{r}"
    after = json.loads(reg.read_text(encoding="utf-8"))["assets"][aid]
    assert after["state"] == "formal" and after["admitted_at"], "转正没落 admitted_at"
    assert after["versions"], "转正前没打版本快照，回滚将无物可回"
    assert (dir_path / after["versions"][-1]["snapshot"]).exists(), "快照没真写到磁盘"
    assert D.check(root=dir_path, registry=reg) == [], "转正后的账应自洽"


def test_admission_rejects_too_few_cases_and_unfinished_runs():
    """用例数 <3、或某次没跑全，都不许转正（这是「场景太少不算验证过」的机器版）。"""
    ok, why = D.admit_ready({"cases": 2, "runs": green(2, 3)})
    assert not ok and "场景太少" in why

    partial = {"cases": 5,
               "runs": green(5, 2) + [{"at": "x", "exit": 0, "passed": 4, "total": 5, "seconds": 1}]}
    ok, why = D.admit_ready(partial)
    assert not ok and "没跑全" in why, f"4/5 也当全绿就错了：{why}"


# ---------------------------------------------------------------- 3. 判据只认退出码
def test_parse_counts_handles_comma_and_plain_summaries():
    """真实踩过的解析坑：「1 failed, 1 passed in 2.4s」里 `failed,` 带逗号，旧写法整段丢。"""
    assert D.parse_counts("...\n1 failed, 1 passed in 2.38s") == (1, 1)
    assert D.parse_counts("5 passed in 1.05s") == (5, 0)
    assert D.parse_counts("3 passed, 2 warnings in 0.10s") == (3, 0)
    assert D.parse_counts("no tests ran in 0.01s") == (0, 0)


def test_evaluate_uses_exit_code_and_forged_records_are_caught(probe_repo, monkeypatch):
    """真跑一个会红的用例：记下来必须是红；把 exit 改成 0 而不改 passed，check 要抓。"""
    dir_path = write_contract(probe_repo, {"test_a_contract.py": 2})
    (dir_path / "hl_tests/integration/test_a_contract.py").write_text(
        "def test_ok():\n    assert True\n\n\ndef test_bad():\n    assert 1 == 2\n", encoding="utf-8")
    patch_map(monkeypatch, ["test_a_contract.py"])
    reg = dir_path / ".dual/assets.json"
    D.scan(root=dir_path, registry=reg)
    aid = "hl_tests__integration__test_a_contract"

    rec = D.evaluate(aid, root=dir_path, registry=reg)
    assert rec["exit"] != 0, f"用例里有一个必失败，退出码却是 {rec['exit']}"
    assert (rec["passed"], rec["total"]) == (1, 2), f"计数读错了：{rec}"
    assert json.loads(reg.read_text(encoding="utf-8"))["assets"][aid]["state"] == "draft", \
        "跑红了却升了状态（只有绿才进 trial）"

    # 手改账本：把 exit 改成 0，但 passed 仍是 1/2
    data = json.loads(reg.read_text(encoding="utf-8"))
    data["assets"][aid]["runs"][-1]["exit"] = 0
    reg.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    probs = D.check(root=dir_path, registry=reg)
    assert any("没跑全" in p for p in probs), f"把 red 改成 green 没被发现：{probs}"


# ---------------------------------------------------------------- 4. 回滚
def test_rollback_restores_the_previous_snapshot(tmp_path, monkeypatch):
    """转正 → 回滚：state 必须退回 trial，runs 也回到快照那一刻。"""
    dir_path = write_contract(tmp_path, {"test_a_contract.py": 4})
    patch_map(monkeypatch, ["test_a_contract.py"])
    reg = tmp_path / ".dual/assets.json"
    D.scan(root=dir_path, registry=reg)
    aid = "hl_tests__integration__test_a_contract"

    data = json.loads(reg.read_text(encoding="utf-8"))
    data["assets"][aid].update({"state": "trial", "runs": green(4, 3)})
    reg.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert D.admit(root=dir_path, registry=reg)["promoted"] == [aid]

    data = json.loads(reg.read_text(encoding="utf-8"))
    data["assets"][aid]["runs"].append({"at": "later", "exit": 1, "passed": 0, "total": 0, "seconds": 1})
    reg.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    r = D.rollback(aid, root=dir_path, registry=reg)
    assert r["restored_state"] == "trial", f"回滚后应是 trial，实际 {r['restored_state']}"
    assert r["runs"] == 3, f"回滚后 runs 应回到快照那 3 条，实际 {r['runs']}"

# ---------------------------------------------------------------- 5. 元资产（外层循环）
def _formal(domain, cases=4):
    return {"path": f"hl_tests/{domain}_contract.py", "domain": domain, "kind": "domain-skill",
            "state": "formal", "cases": cases, "runs": green(cases, 3),
            "admitted_at": "2027-01-02T10:00:00+08:00", "versions": []}


def test_meta_admission_requires_two_domains_and_each_must_have_formal_asset(tmp_path):
    """元资产要 ≥2 个领域验证；而且「验证过」不许拿一个还没有正式资产的空领域来凑。"""
    reg = write_reg(tmp_path, {"version": 1, "assets": {"sft__a": _formal("sft")}})
    mp = reg.with_name("meta.json")

    D.meta_add("m1", "某方法", "meta-skill", "sft", "证据 A", mp)
    ok, why = D.meta_ready(D.meta_load(mp)["meta"]["m1"], D.load(reg)["assets"])
    assert not ok and "只在 1 个领域" in why, f"单领域也判达标了：{why}"

    D.meta_add("m1", "某方法", "meta-skill", "gate", "证据 B", mp)
    ok, why = D.meta_ready(D.meta_load(mp)["meta"]["m1"], D.load(reg)["assets"])
    assert not ok and "还没有任何正式域资产" in why, f"空领域被当成「验证过」：{why}"
    assert D.meta_admit(mp, reg)["promoted"] == [], "门槛没挡住，照样转正了"

    data = D.load(reg)
    data["assets"]["gate__b"] = _formal("gate")
    D.save(reg, data)
    assert D.meta_admit(mp, reg)["promoted"] == ["m1"], "两个领域都有正式资产了还不转正？"
    item = D.meta_load(mp)["meta"]["m1"]
    assert item["state"] == "formal" and item["admitted_at"]


def test_meta_check_flags_a_domain_that_has_no_domain_asset(tmp_path):
    """账上写「在 blob 领域验证过」，但领域资产账里根本没有 blob —— 必须报出来。"""
    reg = write_reg(tmp_path, {"version": 1, "assets": {}})
    D.meta_add("m2", "某方法", "meta-skill", "blob", "证据", reg.with_name("meta.json"))
    probs = D.check(root=tmp_path, registry=reg)
    assert any("没有这个领域" in p for p in probs), f"空领域没被点名：{probs}"


def test_meta_add_rejects_unknown_kind_and_empty_evidence(tmp_path):
    """只有四种元资产类型，且证据不许空——「验证过」不能是一句话都没有。"""
    mp = tmp_path / "meta.json"
    with pytest.raises(SystemExit):
        D.meta_add("x", "标题", "meta-magic", "sft", "证据", mp)
    with pytest.raises(SystemExit):
        D.meta_add("x", "标题", "meta-skill", "sft", "   ", mp)
