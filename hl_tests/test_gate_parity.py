"""门禁定义的「三处不漂移」契约。

门禁现在有三处表达：`hl_checks/gate_steps.json`（事实源）、`hl_checks/run_gate.ps1`（本地手动）、
`.github/workflows/hl-gate.yml`（CI）。任何一处单独改，都会让「本地过了 CI 却红」或反过来。
这类漂移不会报错，只会让人慢慢不信任门禁——所以要一条用例钉住。

钉什么：
    1. 两处跑的 pytest 命令**逐字一致**（含 `-p no:cacheprovider` 与 `--ignore=hl_tests/holdout`）；
    2. 静态债预算只有一个数：json 的 value、yml 的 `-le N`、ps1 的 `$budget = N`、hl.config.json 的判据值，全相等；
    3. holdout 在 CI 与本地门禁里都必须被排除（放进去就等于把验真集喂熟）；
    4. 留痕运行器写出的记录形状可用，且**不**去污染 `gate_hits`（那是 CI 口径）。
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STEPS = json.loads((ROOT / "hl_checks/gate_steps.json").read_text(encoding="utf-8"))
CFG = json.loads((ROOT / "hl.config.json").read_text(encoding="utf-8"))
PS1 = (ROOT / "hl_checks/run_gate.ps1").read_text(encoding="utf-8-sig")  # 该文件存为 UTF-8 BOM
YML = (ROOT / ".github/workflows/hl-gate.yml").read_text(encoding="utf-8")
PYTEST_CMD = next(s["cmd"] for s in STEPS["steps"] if s["id"] == "invariants") if any(
    s["id"] == "invariants" for s in STEPS["steps"]) else ""


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def test_pytest_command_identical_in_all_three():
    """同一条 pytest 命令必须三处逐字一致，否则本地与 CI 跑的不是同一件事。"""
    assert PYTEST_CMD, "gate_steps.json 缺 invariants 步骤"
    assert norm(PYTEST_CMD) in norm(PS1), "run_gate.ps1 里的 pytest 命令与 gate_steps.json 不一致"
    assert norm(PYTEST_CMD) in norm(YML), "hl-gate.yml 里的 pytest 命令与 gate_steps.json 不一致"


def test_lint_budget_has_single_number():
    """静态债预算只能有一个数：四处全部相等，改一处就红。"""
    step = next((s for s in STEPS["steps"] if s["id"] == "static_debt"), None)
    assert step is not None, "gate_steps.json 缺 static_debt 步骤"
    budget = step["value"]
    assert step["op"] == "<="

    ps1_budget = re.search(r"\$budget\s*=\s*(\d+)", PS1)
    assert ps1_budget, "run_gate.ps1 里找不到 $budget"
    assert int(ps1_budget.group(1)) == budget, f"ps1 预算 {ps1_budget.group(1)} ≠ json {budget}"

    yml_budget = re.search(r"-le\s+(\d+)", YML)
    assert yml_budget, "hl-gate.yml 里找不到 -le N 的预算"
    assert int(yml_budget.group(1)) == budget, f"yml 预算 {yml_budget.group(1)} ≠ json {budget}"

    cfg_lint = next((c for c in CFG["checks"] if c["id"] == "lint"), None)
    assert cfg_lint is not None, "hl.config.json 缺 lint 判据"
    assert cfg_lint["judge"]["value"] == budget, f"hl.config.json 的 lint 判据 {cfg_lint['judge']['value']} ≠ json {budget}"


def test_holdout_never_enters_gate():
    """holdout 必须同时被本地门禁与 CI 排除；一旦进去，它就不再是验真集。"""
    assert "--ignore=hl_tests/holdout" in PYTEST_CMD
    assert "--ignore=hl_tests/holdout" in norm(YML), "CI 的 pytest 没有排除 holdout"
    # 除了那条 ignore，任何一处都不许出现「直接跑 holdout」的命令
    assert "pytest hl_tests/holdout" not in norm(PS1)
    assert "pytest hl_tests/holdout" not in norm(YML)


def test_runner_record_shape_and_gate_hits_untouched(tmp_path):
    """留痕运行器：记录形状可用，且只动 local_gate_runs，不动 gate_hits。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_gate_steps", ROOT / "hl_checks/run_gate_steps.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    run = {"at": "2027-01-01T00:00:00+08:00", "runner": "local-manual", "head": "abc1234",
           "verdict": "FAIL", "durationS": 1.0, "steps": [{"id": "invariants", "ok": False,
                                                          "detail": "exit=1", "ms": 1.0}]}
    runs = tmp_path / "gate_runs.jsonl"
    mod.append_record(run, runs)
    got = json.loads(runs.read_text(encoding="utf-8").strip())
    assert got == run, "写入的记录被改写了"

    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps({"gate_mode": "alarm", "gate_hits": {"blocked": 0, "alarmed": 0}}),
                          encoding="utf-8")
    mod.bump_local_stats(run, state_file)
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["gate_hits"] == {"blocked": 0, "alarmed": 0}, "本地手跑污染了 CI 的 gate_hits"
    assert state["local_gate_runs"]["total"] == 1
    assert state["local_gate_runs"]["red"] == 1


@pytest.mark.parametrize("step", STEPS["steps"], ids=[s["id"] for s in STEPS["steps"]])
def test_step_declaration_is_complete(step):
    """每一步都要有可判的判据，不允许「跑一下看看」这种写法。"""
    assert step.get("title"), f"{step['id']} 缺 title"
    assert step["expect"] in ("exit_code", "stdout_int"), f"{step['id']} 判据类型不支持"
    if step["expect"] == "stdout_int":
        assert isinstance(step.get("value"), int), f"{step['id']} 的 stdout_int 判据必须给整数阈值"
    assert step.get("timeout", 0) > 0


@pytest.mark.parametrize("step", STEPS["steps"], ids=[s["id"] for s in STEPS["steps"]])
def test_every_step_is_wired_in_all_three_places(step):
    """事实源里声明的每一步，都必须真的在本地脚本和 CI 里被执行。

    这条补的是 parity 的漏洞：以前只钉住 pytest 命令与静态债预算这两个「特例」，
    于是新增一步（比如文档数字）时，json 改了、ps1 与 yml 忘了加，三处照样绿，
    而这一步其实从来没跑过——门禁看起来更严，实际更松。
    """
    cmd = norm(step["cmd"])
    assert cmd in norm(PS1), f"run_gate.ps1 没有执行 {step['id']}：{step['cmd']}"
    assert cmd in norm(YML), f"hl-gate.yml 没有执行 {step['id']}：{step['cmd']}"


def test_no_python_file_carries_exec_bit():
    """跨平台一致性：没有任何被跟踪的 .py 带可执行位。

    这是第一次真实 CI 运行暴露出来的：本机静态债 93、CI 报 95，差的两条都是
    `EXE002 The file is executable but no shebang is present`——Windows 的工作区不保留可执行位，
    所以本机永远看不到这两条；Linux runner 会把 git 里的 100755 还原出来，于是当场变红。
    门禁要在两个平台给出同一个数，就必须把这类「只有一边看得见」的差异钉死。
    """
    import subprocess

    out = subprocess.run(["git", "ls-files", "-s"], cwd=ROOT, check=False,
                         capture_output=True, text=True, timeout=60).stdout
    offenders = [line.split("\t", 1)[1].strip() for line in out.splitlines()
                 if line.startswith("100755") and line.rstrip().endswith(".py")]
    assert not offenders, f"这些 .py 在 git 里带可执行位，Linux 上会多出 EXE002：{offenders}"

def test_doc_numbers_checker_anchors_each_metric_row():
    """「文档数字」检查除了「出现过」，还必须**逐行锚定**——这条钉住锚定机制本身。

    起因是一次真实事故：准出表的覆盖率行停在旧值，而正文别处（复盘引用）写着新值，
    「出现过」的检查全绿，表里的旧数安静存活了一轮。锚定就是为此加的：
    标签所在的那一行必须含当前真值。删掉锚定、或让它匹配不到任何行，这条会红。
    """
    import importlib
    m = importlib.import_module("hl_checks.check_doc_numbers")
    assert len(m.ROW_ANCHORS) >= 4, f"锚定项太少（{len(m.ROW_ANCHORS)}），表格里的数没人逐行核对"
    assert {kind for _, kind in m.ROW_ANCHORS} == set(m.ROW_VALUES), \
        "锚定标签与取值函数不对应，锚上了也拿不到真值"
    samples = {
        "覆盖率": ["| 语句覆盖率 c | ≥ 60% | 48.73% |", "| `c` 覆盖率 | coverage run | 0.4873（**48.73%**） |"],
        "断言密度": ["| 断言密度 | ≥ 1.0 条/用例 | 2.244（276 assert / 123 用例） |"],
        "健康度": ["| 健康度 H | ≥ 0.10 | 0.2499（healthy） |"],
        "反馈时长": ["| 反馈时长 tfb | ≤ 15 分钟 | 0.339 分钟 |"],
        "用例数": ["| 不变量用例 | 123 条全绿 | 123 passed |"],
        "H 样本数": ["- L2（`metrics.json` 18 个 H 样本）、L3（gate_mode=block）"],
    }
    for label_re, kind in m.ROW_ANCHORS:
        for line in samples[kind]:
            assert re.search(label_re, line), f"{kind} 的锚定正则匹配不到这一行：{line}"
