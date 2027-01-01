"""静态债计数：把 ruff 的发现条数打成单个整数，供 hl-loop 用 stdout_int 判据卡住。

口径写死（与基线校准时的命令一致）：
    python -m ruff check . --exclude .archify,.idea,minimind-3,minimind-3-moe,.hl,__pycache__ --output-format concise
只数非空输出行；ruff 自身报错或没装时输出 999999，让评分直接变红而不是静默通过。
"""
import subprocess
import sys

CMD = [sys.executable, "-m", "ruff", "check", "."
       , "--exclude", ".archify,.idea,minimind-3,minimind-3-moe,.hl,__pycache__,.pytest_cache"
       , "--output-format", "concise"]


def main() -> None:
    try:
        proc = subprocess.run(CMD, capture_output=True, text=True, timeout=150, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print(999999)
        return
    text = proc.stdout or ""
    if "error: " in text and proc.returncode not in (0, 1):
        print(999999)
        return
    # 只数真正的发现行：尾巴上的「Found N errors.」「[*] M fixable ...」是汇总行，不算债
    lines = [ln for ln in text.strip().splitlines()
             if ln.strip() and not ln.startswith("Found ") and not ln.startswith("[*]")]
    print(len(lines))


if __name__ == "__main__":
    main()
