"""文档里写死的数字，必须等于已记录的度量。

为什么需要这一条：文档数字是**最容易慢慢变坏**的一类漂移——改代码时顺手改了度量，
忘了回头改文档，于是「文档说 c=23.45%、实测 30.79%」这种矛盾会安静地存活很多轮。
本项目已经踩过至少四次（准出表的用例数、README 的覆盖率、七维表、CI 次数），
每次都是人肉发现。把它变成门禁，就没有下一次。

做法（照 csiv 的 `governance.docs` 语义：先列出「真值」，再逐处比对，端不上就报红）：
    1. 真值只从**已记录的度量**里取：`.csiv/layers.json`（用例数与断言数）、
       `.csiv/observation.json`（七维实测）、`hl_checks/gate_steps.json`（静态债预算）、
       `.csiv/ci_runs.jsonl`（CI 跑过几次）。
    2. 每份需要守数字的文档里必须有一段机器可读的 `<!-- doc-numbers ... -->` 块，
       逐字列出同一批字段。
    3. 块里的每个字段与真值比对；同时校验正文里人能读到的两个数（断言密度、覆盖率百分比）
       与真值一致——机器可读块和正文表格不许各说各话。

退出码：0 全对；1 有任何不一致（打印逐条差异）；2 前置条件缺失（没有块 / 没有度量文件）。

注意边界：这里**不重新测量**，只比对「文档 vs 已记录」。重新测量是
`make_layers.py` / `make_observation.py` 的事；本脚本比它们便宜得多（毫秒级），
所以能进每次提交的门禁。
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ["docs/准出判据.md", "hl_checks/README.md"]
BLOCK = re.compile(r"<!--\s*doc-numbers\s*(.*?)-->", re.DOTALL)
# 每个字段：真值容差（整数不许有容差，浮点给到打印精度的最后一位）
TOL = {"cases": 0, "asserts": 0, "density": 5e-4, "c": 5e-5, "d": 5e-4, "H": 5e-5,
       "tfb": 5e-4, "static_debt": 0}
# 说明：`ci_runs` 故意不进这份契约——CI 运行记录是在**推送之后**才追加的，
# 任何时刻「文档写的次数」都会比现实少一次。这种数没法诚实地钉死，只写在正文里做背景。
# 逐行锚定：标签所在的那一行必须含有当前真值（光「文档里出现过」不算数，见 main() 的注释）
ROW_ANCHORS = [
    # 允许「语句覆盖率 c」「`c` 覆盖率」两种写法：两处表格的标签本来就不一样
    (r"\|\s*[^|]{0,6}覆盖率[^|]{0,8}\|", "覆盖率"),
    (r"\|\s*[^|]{0,6}断言密度[^|]{0,8}\|", "断言密度"),
    (r"\|\s*[^|]{0,6}健康度[^|]{0,8}\|", "健康度"),
    (r"\|\s*[^|]{0,6}反馈时长[^|]{0,8}\|", "反馈时长"),
    (r"\|\s*[^|]{0,6}不变量用例[^|]{0,8}\|", "用例数"),
    # 样本数不在表格里而在一句正文里：本轮真实踩到的洞——成熟度那句写「13 个 H 样本」，
    # 实际已经 18 个，五种表格锚定全部匹配不到它，门禁全绿放过了这句过期数。
    (r"L2（`metrics\.json`\s*\d+\s*个 H 样本）", "H 样本数"),
]
ROW_VALUES = {
    "覆盖率": lambda r: f"{r['c'] * 100:.2f}%",
    "断言密度": lambda r: f"{r['density']:.3f}",
    "健康度": lambda r: f"{r['H']:.4f}",
    "反馈时长": lambda r: f"{r['tfb']:.3f}",
    "用例数": lambda r: str(r["cases"]),
    "H 样本数": lambda r: str(r["H 样本数"]),
}


def truth() -> dict:
    layers = json.loads((ROOT / ".csiv/layers.json").read_text(encoding="utf-8"))
    obs = json.loads((ROOT / ".csiv/observation.json").read_text(encoding="utf-8"))
    hist = json.loads((ROOT / ".csiv/metrics.json").read_text(encoding="utf-8"))["history"]
    steps = json.loads((ROOT / "hl_checks/gate_steps.json").read_text(encoding="utf-8"))
    debt = next(s["value"] for s in steps["steps"] if s["id"] == "static_debt")
    cases = sum(layers[k]["count"] for k in ("unit", "api", "e2e"))
    asserts = sum(layers[k]["asserts"] for k in ("unit", "api", "e2e"))
    return {"cases": cases, "asserts": asserts,
            "density": round(asserts / cases, 4) if cases else 0.0,
            "c": round(obs["c"], 4), "d": round(obs["d"], 4),
            # H 只落在 metrics.json 的最新一个样本里（observation 是七维原始输入，不算 H）
            "H": round(hist[-1]["H"], 4),
            "tfb": round(obs["tfb"], 4), "static_debt": debt,
            "H 样本数": len(hist)}


def parse_block(text: str) -> dict:
    m = BLOCK.search(text)
    if not m:
        raise ValueError("没有 <!-- doc-numbers --> 块")
    out = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"块里这行不是 key: value —— {line}")
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def main() -> int:
    try:
        real = truth()
    except (OSError, KeyError, StopIteration) as exc:
        print(f"[doc_numbers] 拿不到真值：{exc}", file=sys.stderr)
        return 2

    bad, missing = [], []
    for rel in DOCS:
        path = ROOT / rel
        if not path.exists():
            missing.append(f"{rel} 不存在")
            continue
        text = path.read_text(encoding="utf-8")
        try:
            declared = parse_block(text)
        except ValueError as exc:
            missing.append(f"{rel}：{exc}")
            continue

        # 1) 字段齐全且一致
        for field, tol in TOL.items():
            if field not in declared:
                bad.append(f"{rel} 缺字段 {field}")
                continue
            want = real.get(field)
            if want is None:
                continue
            try:
                got = float(declared[field])
            except ValueError:
                bad.append(f"{rel} 的 {field} 不是数字：{declared[field]!r}")
                continue
            if abs(got - float(want)) > tol:
                bad.append(f"{rel} 的 {field} 写的是 {got}，实测 {want}")

        # 2) 正文里人能读到的数字也要对得上，避免「块对、表错」
        for needle, label in ((f"{real['density']:.3f}", "断言密度"),
                              (f"{real['c'] * 100:.2f}%", "覆盖率百分比"),
                              (f"{real['H']:.4f}", "健康度 H")):
            if needle not in text:
                bad.append(f"{rel} 正文里找不到 {label} 的当前真值 {needle}")

        # 3) 再紧一层：光「文档里某处出现过这个数」不够——**那一行本身**必须是对的。
        #    起因是一次真实事故：准出表的覆盖率行还停在 41.32%，而正文别处（复盘引用）写着 46.88%，
        #    于是「出现过」的检查全绿，表里的旧数安静存活。所以按行锚定，谁过期就点谁的名。
        rows_hit = 0
        for label_re, kind in ROW_ANCHORS:
            want = ROW_VALUES[kind](real)
            hits = [ln for ln in text.splitlines() if re.search(label_re, ln)]
            if not hits:
                continue
            rows_hit += 1
            for ln in hits:
                if want not in ln:
                    bad.append(f"{rel} 的「{kind}」那一行没有当前真值 {want}：{ln.strip()[:60]}…")
        if rows_hit < 3:
            bad.append(f"{rel} 里只找到 {rows_hit} 个可锚定的指标行（至少要 3 个），无法逐行核对")

    for item in missing:
        print(f"[doc_numbers] 缺件：{item}", file=sys.stderr)
    if bad:
        print("[doc_numbers] 文档数字与实测不一致（改文档或改正度量，二者不许各说各话）：", file=sys.stderr)
        for item in bad:
            print(f"  - {item}", file=sys.stderr)
        return 1
    if missing:
        return 2

    print(f"[doc_numbers] {len(DOCS)} 份文档、{len(TOL)} 个字段全部对得上："
          f"cases={real['cases']} asserts={real['asserts']} density={real['density']:.3f} "
          f"c={real['c']:.4f} H={real['H']:.4f} debt={real['static_debt']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
