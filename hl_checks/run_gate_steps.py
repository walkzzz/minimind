"""按 `hl_checks/gate_steps.json` 逐步跑门禁，并把每次运行写进 `.csiv/gate_runs.jsonl`。

为什么需要它：门禁「跑没跑过」此前没有任何留痕——`run_gate.ps1` 只在有人想起来时手跑，
CI 从未真执行，于是 csiv 的 `gate_hits` 永远是 `blocked=0 / alarmed=0`，升阻断缺数据。
这个运行器至少把那件事变成可查的：每次跑都留下时间、提交号、逐步退出码、总耗时、判词。

**它明确不冒充 CI**：记录里 `runner` 字段固定写 `local-manual`，并且**不**去改 `gate_hits`
（那是 CI 拦截统计的口径，本地手跑混进去会让「有拦截数据」变成假的）。
本地统计另存 `local_gate_runs`，混不进去。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS_FILE = ROOT / "hl_checks" / "gate_steps.json"
RUNS_FILE = ROOT / ".csiv" / "gate_runs.jsonl"
STATE_FILE = ROOT / ".csiv" / "state.json"
RUNNER = "local-manual"


def bj_now() -> str:
    """北京时间 ISO 字符串（与 .csiv 其余证据文件同口径）。"""
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=False,
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def judge(step: dict, code: int, out: str) -> tuple[bool, str]:
    """把一步的结果判成 ok / not-ok。只认退出码或可解析的数字，不认「看着像过了」。"""
    kind = step.get("expect", "exit_code")
    if kind == "exit_code":
        return code == 0, f"exit={code}"
    if kind == "stdout_int":
        last = (out or "").strip().splitlines()[-1] if (out or "").strip() else ""
        try:
            value = int(last)
        except ValueError:
            return False, f"stdout 末尾不是整数：{last!r}"
        limit = step.get("value")
        op = step.get("op", "<=")
        ok = value <= limit if op == "<=" else value >= limit
        return ok, f"value={value} {op} {limit}"
    return False, f"未知的判据类型：{kind}"


def run_step(step: dict) -> dict:
    started = time.perf_counter()
    try:
        proc = subprocess.run(step["cmd"], shell=True, cwd=ROOT, check=False, capture_output=True,
                              text=True, timeout=step.get("timeout", 600))
        code, out = proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        code, out = 124, f"超时（>{step.get('timeout', 600)}s）"
    ok, detail = judge(step, code, out)
    return {"id": step["id"], "ok": ok, "detail": detail,
            "ms": round((time.perf_counter() - started) * 1000, 1)}


def append_record(run: dict, path: Path = RUNS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(run, ensure_ascii=False) + "\n")


def bump_local_stats(run: dict, path: Path = STATE_FILE) -> None:
    """只更新 `local_gate_runs`，不碰 `gate_hits`（那是 CI 的口径）。"""
    if not path.exists():
        return
    state = json.loads(path.read_text(encoding="utf-8"))
    stat = dict(state.get("local_gate_runs") or {})
    stat["total"] = int(stat.get("total", 0)) + 1
    stat["red"] = int(stat.get("red", 0)) + (0 if run["verdict"] == "PASS" else 1)
    stat["last_at"] = run["at"]
    stat["last_verdict"] = run["verdict"]
    stat["note"] = "本地手动跑出的统计，**不是** CI 拦截数据；gate_hits 只由阻断态门禁计数"
    state["local_gate_runs"] = stat
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="按 gate_steps.json 跑门禁并留痕")
    ap.add_argument("--no-record", action="store_true", help="只跑不写 .csiv/gate_runs.jsonl")
    ap.add_argument("--only", default="", help="只跑指定 id（逗号分隔），用于快查")
    ns = ap.parse_args(argv)

    spec = json.loads(STEPS_FILE.read_text(encoding="utf-8"))
    steps = spec["steps"]
    if ns.only:
        want = {s.strip() for s in ns.only.split(",") if s.strip()}
        steps = [s for s in steps if s["id"] in want]

    started = time.perf_counter()
    results = []
    for i, step in enumerate(steps, 1):
        print(f"步骤 {i}/{len(steps)}：{step['title']}", flush=True)
        res = run_step(step)
        results.append(res)
        print(f"      [{res['id']}] {'OK' if res['ok'] else 'RED'} · {res['detail']} · {res['ms']}ms", flush=True)
        if not res["ok"]:
            print(f"FAIL: {res['id']} 红了，后面的步骤不再跑（门禁不允许跳过红步继续）。", flush=True)
            break

    verdict = "PASS" if all(r["ok"] for r in results) and len(results) == len(steps) else "FAIL"
    run = {
        "at": bj_now(),
        "runner": RUNNER,
        "head": git_head(),
        "verdict": verdict,
        "durationS": round(time.perf_counter() - started, 1),
        "steps": results,
        "stepsFileSha": sha256_of(STEPS_FILE)[:16],
        "configSha": sha256_of(ROOT / "hl.config.json")[:16] if (ROOT / "hl.config.json").exists() else "",
        "note": "本地手动门禁留痕，不等于 CI 运行；见 docs/准出判据.md §3",
    }
    if not ns.no_record:
        append_record(run)
        bump_local_stats(run)
    print(f"{verdict}: 门禁{'通过' if verdict == 'PASS' else '未通过'}（runner={RUNNER}）", flush=True)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
