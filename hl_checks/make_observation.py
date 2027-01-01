"""实测七维观测，交给 csiv-runtime 的 metrics.health 算健康度 H。

为什么要脚本：七维里每一项都得是「跑出来的数」，不能手填。
本脚本只做采集与归一，不给结论；判 H 与分级是 csiv-runtime 的算子职责。

口径（写死，可复算）：
    p    通过率        = 通过用例数 ÷ 收集到的用例数（pytest hl_tests，排除 holdout）
    c    语句覆盖率    = coverage 覆盖行 ÷ 可执行行（source = model/dataset/trainer/scripts）
    d    缺陷密度      = .csiv/issues.jsonl 的条目数 ÷ 被测源码千行数
    e    逃逸率        = post-release ÷ (pre-release + post-release)；台账里没标阶段的不进分母
    tau  修复时长      = 每条缺陷 fixed_at − found_at 的小时数均值
    tfb  反馈时长      = 门禁用例实跑墙钟（分钟），即「改完代码到拿到判决」的等待
    f    flaky 率      = 连跑两遍结果不一致的用例数 ÷ 用例总数

用法：python hl_checks/make_observation.py [--out .csiv/observation.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRS = ["model", "dataset", "trainer", "scripts"]
TESTS = Path("hl_tests")
IGNORE = "hl_tests/holdout"
ISSUES = Path(".csiv") / "issues.jsonl"


def run_pytest(extra: list[str]) -> tuple[int, dict[str, str], float]:
    """跑一遍用例，返回 (退出码, {用例id: 结果}, 墙钟秒)。结果取自 junit xml，不靠数点。"""
    with tempfile.TemporaryDirectory() as td:
        xml_path = Path(td) / "out.xml"
        cmd = [sys.executable, "-m", "pytest", str(TESTS), f"--ignore={IGNORE}",
               "-q", "--no-header", f"--junitxml={xml_path}", *extra]
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", check=False)
        wall = time.time() - t0
        outcomes: dict[str, str] = {}
        if xml_path.is_file():
            for case in ET.parse(xml_path).getroot().iter("testcase"):
                name = f"{case.get('classname')}::{case.get('name')}"
                bad = [c for c in case if c.tag in ("failure", "error")]
                outcomes[name] = "failed" if bad else ("skipped" if any(c.tag == "skipped" for c in case) else "passed")
        return proc.returncode, outcomes, wall


def coverage_ratio() -> tuple[float | None, dict]:
    """覆盖率：一次 coverage run 取 statements / covered。coverage 没装就返回 None（记不可测）。"""
    with tempfile.TemporaryDirectory() as td:
        data = Path(td) / ".coverage"
        rep = Path(td) / "cov.json"
        try:
            run = subprocess.run([sys.executable, "-m", "coverage", "run", f"--data-file={data}",
                                  f"--source={','.join(SOURCE_DIRS)}",
                                  "-m", "pytest", str(TESTS), f"--ignore={IGNORE}", "-q", "--no-header"],
                                 cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", check=False)
            if run.returncode != 0:
                return None, {"why": "coverage run 失败（用例未全过？）", "exit": run.returncode}
            out = subprocess.run([sys.executable, "-m", "coverage", "json", f"--data-file={data}",
                                  "-o", str(rep), "--pretty-print"], cwd=ROOT,
                                 capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", check=False)
            if out.returncode != 0 or not rep.is_file():
                return None, {"why": "coverage json 失败", "stderr": out.stderr[-400:]}
            doc = json.loads(rep.read_text(encoding="utf-8"))
            tot = doc.get("totals", {})
            stmts, covered = tot.get("num_statements"), tot.get("covered_lines")
            if not stmts:
                return None, {"why": "没有可执行行统计", "totals": tot}
            # 补充口径：只算「库代码」（model/ 与 dataset/），不含 train_*.py 这类 CLI 入口脚本。
            # 这不是主口径，只为把「脚本 main 没跑」与「库没测到」两件事分开看。
            lib_stmts = lib_cov = 0
            for name, item in (doc.get("files") or {}).items():
                key = name.replace("\\", "/")
                if key.startswith(("model/", "dataset/")):
                    s = item.get("summary", {})
                    lib_stmts += s.get("num_statements", 0)
                    lib_cov += s.get("covered_lines", 0)
            lib = round(lib_cov / lib_stmts, 4) if lib_stmts else None
            return round(covered / stmts, 4), {"statements": stmts, "covered": covered,
                                               "percent": tot.get("percent_covered_display"),
                                               "lib_scope": {"statements": lib_stmts,
                                                             "covered": lib_cov, "c": lib,
                                                             "note": "只算 model/ 与 dataset/，不含 trainer/scripts 的入口脚本"}}
        except FileNotFoundError:
            return None, {"why": "未安装 coverage"}


def source_kloc() -> tuple[float, dict]:
    """被测源码千行数：非空、非纯注释行。"""
    total, files = 0, 0
    for d in SOURCE_DIRS:
        for p in (ROOT / d).rglob("*.py"):
            files += 1
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    total += 1
    return total / 1000.0, {"lines": total, "files": files}


def load_issues() -> list[dict]:
    path = ROOT / ISSUES
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def hours_between(a: str, b: str) -> float | None:
    def parse(s: str) -> datetime:
        return datetime.fromisoformat(s)
    try:
        return (parse(b) - parse(a)).total_seconds() / 3600.0
    except (TypeError, ValueError):
        return None


def append_history(values: dict) -> dict:
    """把本次观测记进 .csiv/metrics.json 的 history，并用算子算 H（不手填 H）。

    csiv 的 failure.diagnose 把「度量样本数」当输入：没有样本就记「反馈断裂不可测」。
    样本必须是真测过的条目，所以这里只在成功采集后追加，一次采集一条。
    """
    hist_path = ROOT / ".csiv" / "metrics.json"
    doc = {"history": []}
    if hist_path.is_file():
        try:
            doc = json.loads(hist_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {"history": []}
    doc.setdefault("history", [])

    sys.path.insert(0, r"C:\Users\Administrator\.agents\skills\csiv-runtime")
    from csiv_runtime.core import Context, Ledger, MsgHub, Store
    from csiv_runtime.core.operator import REGISTRY

    root = str(ROOT)
    ctx = Context(run_id="obs", project_dir=root, store=Store(root), ledger=Ledger(root), bus=MsgHub())
    thr = REGISTRY.get("metrics.thresholds").invoke(ctx, {}, risk="internal", project=root)
    thr_val = (getattr(thr, "outputs", {}) or {}).get("thresholds")
    got = REGISTRY.get("metrics.health").invoke(ctx, {}, values=values, risk="internal", thresholds=thr_val)
    out = getattr(got, "outputs", {}) or {}
    entry = {"at": datetime.now().astimezone().isoformat(timespec="seconds"),
             "H": out.get("H"), "band": out.get("band"), "values": values,
             "source": "hl_checks/make_observation.py"}
    doc["history"].append(entry)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".csiv/observation.json")
    ap.add_argument("--no-history", action="store_true", help="只出观测，不往 .csiv/metrics.json 追加样本")
    args = ap.parse_args()

    # ---- p / tfb：第一遍就是「门禁反馈」本身 ----
    code1, out1, wall = run_pytest([])
    total = len(out1)
    passed = sum(1 for v in out1.values() if v == "passed")
    p = round(passed / total, 4) if total else None
    tfb = round(wall / 60.0, 4)

    # ---- f：第二遍只比结果集合，不重跑覆盖率 ----
    _, out2, _ = run_pytest([])
    flaky_ids = sorted(k for k in set(out1) | set(out2) if out1.get(k) != out2.get(k))
    f = round(len(flaky_ids) / total, 4) if total else None

    # ---- c ----
    c, cov_evidence = coverage_ratio()

    # ---- d / e / tau：全部来自缺陷台账 ----
    issues = load_issues()
    kloc, loc_evidence = source_kloc()
    d = round(len(issues) / kloc, 4) if kloc else None
    post = sum(1 for r in issues if r.get("found_phase") == "post-release")
    pre = sum(1 for r in issues if r.get("found_phase") == "pre-release")
    labeled = post + pre
    e = round(post / labeled, 4) if labeled and len(issues) and labeled / len(issues) >= 0.8 else None
    deltas = [x for x in (hours_between(r.get("found_at", ""), r.get("fixed_at", "")) for r in issues) if x is not None]
    tau = round(statistics.fmean(deltas), 4) if deltas else None

    values = {"p": p, "c": c, "d": d, "e": e, "tau": tau, "tfb": tfb, "f": f}
    doc = {
        # 七维平铺在顶层：metrics.health 的 values 端口按顶层键取值，嵌在子字典里会被当成「缺项」
        **values,
        "at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "values": values,
        "provenance": {
            "p": {"cmd": f"pytest {TESTS} --ignore={IGNORE}", "collected": total, "passed": passed},
            "tfb": {"wall_seconds": round(wall, 2), "note": "门禁用例实跑墙钟，含解释器启动"},
            "f": {"rerun_diff": flaky_ids, "note": "连跑两遍结果不一致的用例；空列表即本次未观察到抖动"},
            "c": cov_evidence,
            "d": {"issues": len(issues), "kloc": round(kloc, 3), **loc_evidence},
            "e": {"post": post, "pre": pre, "labeled": labeled,
                  "note": "本项目从未发布：e 按定义算得 0，不含任何质量结论"},
            "tau": {"samples_hours": [round(x, 4) for x in deltas]},
        },
        "issues_file": str(ISSUES),
        "missing": [k for k, v in values.items() if v is None],
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc["values"], ensure_ascii=False))
    print(f"-> {out}")
    if not args.no_history:
        try:
            entry = append_history(values)
            print(f"H={entry['H']} band={entry['band']} -> .csiv/metrics.json（第 {len(json.loads((ROOT / '.csiv/metrics.json').read_text(encoding='utf-8'))['history'])} 个样本）")
        except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            # 算子不可用不该让采集失败：观测文件已落盘，只记一句
            print(f"跳过 history 追加：{exc}", file=sys.stderr)
    if code1 != 0:
        print(f"注意：用例退出码 {code1}（通过率按 junit 结果统计，不因非零退出而掩盖）", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
