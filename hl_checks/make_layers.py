"""测量测试分层，产出 `.csiv/layers.json`（给 csiv-runtime 的 structure.assess 用）。

口径写死、可复算：
    count   = pytest --collect-only 在该层目录里收集到的用例数
    minutes = 该层实跑一遍的墙钟（分钟，两位小数）
    asserts = 该层测试文件里 `assert` 语句的条数（ast 数出来，不是估的）

分层怎么分（按「被测边界」而不是按文件放在哪）：
    unit  顶层 `hl_tests/*.py` —— 单件契约：形状、异常、掩码、编码、边界值
    api   `hl_tests/integration/` —— 拼装契约：真 tokenizer + 真 Dataset + 真模型串起来跑
    e2e   本仓库没有 —— 需要起服务/跑完整训练脚本，秒级跑不完，如实写 0，不拿别的层凑数
"""
import ast
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# unit 目录下面还套着 integration，收集时要显式排掉，否则同一批用例被数进两层
LAYERS = {
    "unit": ("hl_tests", ["--ignore=hl_tests/integration"]),
    "api": ("hl_tests/integration", []),
}
ASSERT_DIRS = {"unit": "hl_tests", "api": "hl_tests/integration"}
OUT = ROOT / ".csiv" / "layers.json"


def _pytest(args: list[str]) -> tuple[str, float]:
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-m", "pytest", *args, "-q", "-p", "no:cacheprovider"],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    return (proc.stdout or "") + (proc.stderr or ""), round((time.time() - t0) / 60, 2)


def collect_count(rel: str, extra: list[str]) -> int:
    out, _ = _pytest([rel, "--collect-only", "--ignore=hl_tests/holdout", *extra])
    m = re.search(r"(\d+) tests collected", out)
    return int(m.group(1)) if m else 0


def run_once(rel: str, extra: list[str]) -> float:
    _, minutes = _pytest([rel, "--ignore=hl_tests/holdout", *extra])
    return minutes


def count_asserts(rel: str) -> int:
    """只数这一层目录里的测试文件；integration 在 unit 目录之下，所以要排除掉重复计数。"""
    base = ROOT / rel
    total = 0
    for path in base.rglob("test_*.py"):
        rel_path = path.relative_to(base).as_posix()
        if rel == "hl_tests" and rel_path.startswith("integration/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        total += sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
    return total


def main() -> None:
    doc = {}
    for layer, (rel, extra) in LAYERS.items():
        doc[layer] = {"count": collect_count(rel, extra), "minutes": run_once(rel, extra),
                      "asserts": count_asserts(ASSERT_DIRS[layer])}
    doc["e2e"] = {"count": 0, "minutes": 0, "asserts": 0}
    doc["note"] = ("unit = hl_tests 顶层（单件契约）；api = hl_tests/integration（拼装契约）；"
                   "e2e 如实为 0（本仓库没有起服务/跑完整训练脚本的用例）。数字由 hl_checks/make_layers.py 实测，可复算。")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(doc, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
