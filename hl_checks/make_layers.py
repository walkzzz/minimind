"""测量测试分层，产出 `.csiv/layers.json`（给 csiv-runtime 的 structure.assess 用）。

口径写死、可复算：
    count   = pytest --collect-only 收集到的用例数
    minutes = 实跑一遍的墙钟时间（分钟，保留两位）
    asserts = 测试文件里 `assert` 语句的条数（ast 数出来，不是估的）

分层怎么分：本仓库只有单元级冒烟/不变量用例（CPU 秒级、不起服务、不点浏览器），
所以 unit 之外没有 api / e2e。宁可写 0，也不把单元用例塞进别的层凑数。
"""
import ast
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT / "hl_tests"
OUT = ROOT / ".csiv" / "layers.json"


def collect_count() -> int:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "hl_tests", "-q", "--collect-only",
         "-p", "no:cacheprovider", "--ignore=hl_tests/holdout"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    m = re.search(r"(\d+) tests collected", proc.stdout or "")
    return int(m.group(1)) if m else 0


def run_once() -> float:
    t0 = time.time()
    subprocess.run(
        [sys.executable, "-m", "pytest", "hl_tests", "-q",
         "-p", "no:cacheprovider", "--ignore=hl_tests/holdout"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    return round((time.time() - t0) / 60, 2)


def count_asserts() -> int:
    total = 0
    for path in TESTS_DIR.rglob("test_*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        total += sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
    return total


def main() -> None:
    unit = {"count": collect_count(), "minutes": run_once(), "asserts": count_asserts()}
    doc = {"unit": unit, "api": {"count": 0, "minutes": 0, "asserts": 0},
           "e2e": {"count": 0, "minutes": 0, "asserts": 0},
           "note": "本仓库无 API/E2E 测试；unit = hl_tests（不含 holdout）。数字由 hl_checks/make_layers.py 实测，可复算。"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(doc, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
