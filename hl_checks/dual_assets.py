"""双循环资产仓库（最小可用版）：把「契约用例」当成资产，用机器判据决定谁能转正。

为什么需要它：本仓库已经有 `hl_tests/`（41+ 条契约）和门禁，但**用例和「资产」之间没有账**。
谁在保护哪个模块、跑了多少次、最近一次是绿是红、能不能算「已验证」——全靠人记。人一记，
就会出现「这个契约昨天还红着，今天当它有效」这种事。所以照 `dual-loop-agent` 的三态与准入规则
补一层**账面**：

    草稿态 draft   —— 文件存在、还没跑够；可手动跑，不许当作「已验证」引用
    试用态 trial   —— 跑过但没连续绿够，允许试用、不允许对外声称
    正式态 formal  —— **尾部连续 3 次全绿且用例数 ≥3** 才准转正；转正后才是「本仓库的资产」

防自欺（照 `dual-loop-agent` 的硬规则）：
    1. 判据只有 pytest 退出码，脚本不认任何手写的 score；
    2. 转正不看人的判断，只看 `runs` 的尾部连续绿（`admit()` 是唯一入口）；
    3. `check()` 会对「state=formal 但记录不够」的账直接报红——手改 JSON 充不了数；
    4. 回滚是默认动作：`rollback()` 恢复上一版的完整资产快照。

用法（全部带 `--registry` 便于用例指向临时账本）：
    python hl_checks/dual_assets.py scan          # 扫磁盘 → 登记新资产为 draft
    python hl_checks/dual_assets.py eval --all    # 跑一遍，记一次 run（只认退出码）
    python hl_checks/dual_assets.py admit         # 达标的 draft/trial → formal
    python hl_checks/dual_assets.py list          # 看账
    python hl_checks/dual_assets.py detail <id>   # 看单个资产的历史
    python hl_checks/dual_assets.py rollback <id> # 回到上一版
    python hl_checks/dual_assets.py check         # 账面一致性（门禁第 4 步用它，毫秒级）
"""
import argparse
import ast
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / ".dual/assets.json"
def snapshots_dir(root: Path) -> Path:
    """快照目录必须跟着传入的 root 走——否则把 root 指向临时仓库时，快照会写进真仓库。"""
    return root / ".dual/snapshots"
ADMIT_RUNS = 3        # 准入：尾部连续 3 次全绿
# 元资产（外层循环）：只认四种类型，且必须在 ≥2 个**有正式资产**的领域里被验证过。
META_KINDS = ("meta-skill", "meta-workflow", "meta-strategy", "meta-prompt")
META_MIN_DOMAINS = 2
ADMIT_CASES = 3       # 准入：用例数下限（场景太少不算「验证过」）
CONTRACT_DIRS = ("hl_tests", "hl_tests/integration")
SKIP_FILES = {"__init__.py"}
HOLDOUT = "holdout"   # 不在 CI 里跑，也就不进资产账

# 文件名 → (领域, 资产类型)。不在这里的文件会被 scan 拒绝登记：宁可报错，也不许「自动认领」。
DOMAIN_MAP = {
    "test_gate_parity.py": ("gate", "domain-skill"),
    "test_dual_assets.py": ("gate", "domain-skill"),
    "test_math_sandbox.py": ("rl", "domain-skill"),
    "test_toolcall_parse.py": ("rl", "domain-skill"),
    "test_model_invariants.py": ("data", "domain-skill"),
    "test_logits_keep.py": ("data", "domain-skill"),
    "test_pretrain_labels.py": ("sft", "domain-skill"),
    "test_sft_supervision.py": ("sft", "domain-skill"),
    "test_cache_labels.py": ("sft", "domain-skill"),
    "test_rep_cap.py": ("sft", "domain-skill"),
    "test_pipeline_contract.py": ("data", "domain-workflow"),
    "test_train_epoch_contract.py": ("sft", "domain-workflow"),
    "test_train_lora_dpo_contract.py": ("sft", "domain-workflow"),
    "test_train_lora_entry_contract.py": ("sft", "domain-workflow"),
    "test_pretrain_sft_entry_contract.py": ("sft", "domain-workflow"),
    "test_train_distillation_contract.py": ("sft", "domain-workflow"),
    "test_train_grpo_contract.py": ("rl", "domain-workflow"),
    "test_train_agent_contract.py": ("rl", "domain-workflow"),
    "test_train_ppo_contract.py": ("rl", "domain-workflow"),
    "test_rollout_engine_contract.py": ("rl", "domain-workflow"),
    "test_train_tokenizer_contract.py": ("data", "domain-workflow"),
    "test_lm_dataset_contract.py": ("data", "domain-workflow"),
    "test_trainer_utils_contract.py": ("sft", "domain-skill"),
    "test_script_isomorphism.py": ("gate", "domain-skill"),
    "test_chat_api_entry_contract.py": ("serve", "domain-workflow"),
    "test_convert_model_contract.py": ("serve", "domain-workflow"),
}


def now() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def load(registry: Path) -> dict:
    if registry.exists():
        return json.loads(registry.read_text(encoding="utf-8"))
    return {"version": 1, "assets": {}}


def save(registry: Path, data: dict) -> None:
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def count_cases(path: Path) -> int:
    """用例数用 `ast` 数 `def test_` —— 不执行模块，也就不受导入期副作用影响。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    n = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            n += 1
    return n


def contract_files(root: Path) -> list:
    out = []
    for rel in CONTRACT_DIRS:
        d = root / rel
        if not d.is_dir():
            continue
        for p in sorted(d.glob("test_*.py")):
            if p.name in SKIP_FILES:
                continue
            out.append(p)
    return out


def asset_id(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix().replace("/", "__").removesuffix(".py")


def scan(root: Path = ROOT, registry: Path = REGISTRY) -> dict:
    """磁盘 → 账本：新契约登记为 draft；未在 DOMAIN_MAP 里的文件直接拒绝（不许自动认领）。"""
    data = load(registry)
    unknown, added = [], []
    for path in contract_files(root):
        if path.name not in DOMAIN_MAP:
            unknown.append(path.name)
            continue
        aid = asset_id(path, root)
        if aid in data["assets"]:
            # 用例数变了要跟着更新，否则「用例数 ≥3」的准入判据会过期
            data["assets"][aid]["cases"] = count_cases(path)
            continue
        domain, kind = DOMAIN_MAP[path.name]
        data["assets"][aid] = {
            "path": path.relative_to(root).as_posix(),
            "domain": domain,
            "kind": kind,
            "state": "draft",
            "cases": count_cases(path),
            "runs": [],
            "admitted_at": None,
            "versions": [],
        }
        added.append(aid)
    if unknown:
        raise SystemExit(f"[scan] 这些契约文件没在 DOMAIN_MAP 里登记领域，拒绝自动认领：{unknown}")
    save(registry, data)
    return {"added": added, "total": len(data["assets"])}


def parse_counts(stdout: str) -> tuple:
    """从 pytest 尾巴里读 (passed, failed)。逗号必须先去掉：`1 failed, 1 passed` 里的 `failed,` 带逗号。
    读不到就返回 0 —— 宁可少记也不猜（判据是退出码，这个计数只用来对账）。"""
    tail = " ".join((stdout or "").strip().splitlines()[-3:]).replace(",", " ")
    passed = failed = 0
    words = tail.split()
    for i, w in enumerate(words):
        if w == "passed" and i > 0 and words[i - 1].isdigit():
            passed = int(words[i - 1])
        if w in ("failed", "error", "errors") and i > 0 and words[i - 1].isdigit():
            failed += int(words[i - 1])
    return passed, failed


def run_one(asset: dict, root: Path, timeout: int = 900) -> dict:
    """跑一次并记一条 run。**判据只有退出码**：passed/total 是从输出里读的，用来对账，不参与判定。"""
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", asset["path"], "-q", "-p", "no:cacheprovider"],
        cwd=str(root), capture_output=True, text=True, timeout=timeout, check=False)
    seconds = round(time.time() - t0, 2)
    passed, failed = parse_counts(proc.stdout)
    return {"at": now(), "exit": proc.returncode, "passed": passed,
            "total": passed + failed, "seconds": seconds}


def evaluate(aid: str, root: Path = ROOT, registry: Path = REGISTRY) -> dict:
    data = load(registry)
    asset = data["assets"].get(aid)
    if not asset:
        raise SystemExit(f"[eval] 没有这个资产：{aid}（先跑 scan）")
    if not (root / asset["path"]).exists():
        raise SystemExit(f"[eval] 资产文件的磁盘上没有了：{asset['path']}")
    rec = run_one(asset, root)
    asset["runs"].append(rec)
    asset["runs"] = asset["runs"][-20:]          # 只留最近 20 次，账本不肿胀
    if asset["state"] == "draft" and rec["exit"] == 0:
        asset["state"] = "trial"                  # 绿过一次 → 试用态，仍不许算「已验证」
    save(registry, data)
    return rec


def scenario_count(asset: dict) -> int:
    """「场景数」= max(静态 `def test_` 数, 最近三次 run 里实测到的用例数)。

    为什么不是只用静态数：参数化的契约（比如 `test_train_epoch_contract` 里两条函数展开成 4 个场景）
    静态数会低估真实覆盖面；只用实测数又依赖「跑过」。取两者的最大值，才既能补上参数化，
    又不会让没跑过的资产凭空达标。
    """
    observed = [r.get("total", 0) for r in asset["runs"][-ADMIT_RUNS:]]
    return max([asset.get("cases", 0)] + observed)


def admit_ready(asset: dict) -> tuple:
    """准入判定（纯函数，便于用例直接验）：返回 (ok, 原因)。"""
    n = scenario_count(asset)
    if n < ADMIT_CASES:
        return False, f"用例数 {n} < {ADMIT_CASES}，场景太少"
    tail = asset["runs"][-ADMIT_RUNS:]
    if len(tail) < ADMIT_RUNS:
        return False, f"只跑过 {len(tail)} 次，准入要连续 {ADMIT_RUNS} 次"
    for r in tail:
        if r["exit"] != 0:
            return False, f"尾部有红记录（exit={r['exit']}）"
        if r["total"] and r["passed"] != r["total"]:
            return False, f"有一次没跑全（{r['passed']}/{r['total']}）"
    return True, "连续 3 次全绿"


def admit(root: Path = ROOT, registry: Path = REGISTRY) -> dict:
    """draft/trial → formal 的唯一入口。转正前打一份版本快照，回滚才有东西可回。"""
    data = load(registry)
    promoted, kept = [], {}
    for aid, asset in data["assets"].items():
        if asset["state"] == "formal":
            asset["versions"] = asset["versions"] or []
            continue
        ok, why = admit_ready(asset)
        if ok:
            snap = snapshots_dir(root) / f"{aid}__v{len(asset['versions']) + 1}.json"
            snap.parent.mkdir(parents=True, exist_ok=True)
            snap.write_text(json.dumps(asset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            asset["versions"].append({"version": f"v{len(asset['versions']) + 1}",
                                      "at": now(), "snapshot": str(snap.relative_to(root))})
            asset["state"] = "formal"
            asset["admitted_at"] = now()
            promoted.append(aid)
        else:
            kept[aid] = why
    save(registry, data)
    return {"promoted": promoted, "kept": kept}


def rollback(aid: str, root: Path = ROOT, registry: Path = REGISTRY) -> dict:
    """回到上一版（默认动作）：恢复快照里的 state / runs / admitted_at，并把这次回滚记成一版。"""
    data = load(registry)
    asset = data["assets"].get(aid)
    if not asset or not asset.get("versions"):
        raise SystemExit(f"[rollback] {aid} 没有历史版本可回")
    last = asset["versions"][-1]
    snap_path = root / last["snapshot"]
    if not snap_path.exists():
        raise SystemExit(f"[rollback] 快照文件丢了：{last['snapshot']}")
    prev = json.loads(snap_path.read_text(encoding="utf-8"))
    keep_versions = asset["versions"][:-1]
    restored = dict(prev)
    restored["versions"] = keep_versions + [{"version": f"v{len(keep_versions) + 1}",
                                             "at": now(), "snapshot": last["snapshot"],
                                             "note": "rollback 后的当前态"}]
    data["assets"][aid] = restored
    save(registry, data)
    return {"asset": aid, "restored_state": restored["state"], "runs": len(restored["runs"])}


def meta_path_for(registry: Path) -> Path:
    """元资产账与领域资产账放同一个目录，注入 registry 时元账也跟着走。"""
    return registry.with_name("meta.json")


def meta_load(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"version": 1, "meta": {}}


def meta_save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def meta_add(mid: str, title: str, kind: str, domain: str, evidence: str, path: Path) -> dict:
    """登记一条元资产，并把「在某领域验证过」的证据挂上去（同一条可挂多个领域）。"""
    if kind not in META_KINDS:
        raise SystemExit(f"[meta] 类型只允许 {META_KINDS}，收到 {kind!r}")
    if not evidence.strip():
        raise SystemExit("[meta] 证据不能为空：没证据的「验证过」等于没验证")
    data = meta_load(path)
    item = data["meta"].setdefault(mid, {"title": title, "kind": kind, "state": "draft",
                                         "verified_domains": {}, "admitted_at": None})
    item["title"], item["kind"] = title, kind
    item["verified_domains"][domain] = {"evidence": evidence.strip(), "at": now()}
    meta_save(path, data)
    return item


def meta_ready(item: dict, assets: dict) -> tuple:
    """元资产准入：≥2 个不同领域验证，且**每个领域都得有正式域资产**——不许拿空领域充数。"""
    domains = sorted(item.get("verified_domains", {}))
    formal_domains = {a["domain"] for a in assets.values() if a["state"] == "formal"}
    if len(domains) < META_MIN_DOMAINS:
        return False, f"只在 {len(domains)} 个领域验证过，元资产要 ≥{META_MIN_DOMAINS} 个"
    empty = [d for d in domains if d not in formal_domains]
    if empty:
        return False, f"这些领域还没有任何正式域资产，不能算「验证过」：{empty}"
    for d in domains:
        if not item["verified_domains"][d].get("evidence"):
            return False, f"{d} 领域的验证没有留下证据"
    return True, f"{len(domains)} 个领域（{', '.join(domains)}）都有正式资产且留了证据"


def meta_admit(path: Path, registry: Path) -> dict:
    """元资产转正的唯一入口。"""
    data, assets = meta_load(path), load(registry)["assets"]
    promoted, kept = [], {}
    for mid, item in data["meta"].items():
        if item["state"] == "formal":
            continue
        ok, why = meta_ready(item, assets)
        if ok:
            item["state"] = "formal"
            item["admitted_at"] = now()
            promoted.append(mid)
        else:
            kept[mid] = why
    meta_save(path, data)
    return {"promoted": promoted, "kept": kept}


def meta_check(assets: dict, path: Path) -> list:
    """元资产账的机械校验：formal 必须仍然满足准入，领域必须真的存在。"""
    bad, data = [], meta_load(path)
    for mid, item in sorted(data.get("meta", {}).items()):
        if item.get("kind") not in META_KINDS:
            bad.append(f"元资产 {mid} 的类型不认识：{item.get('kind')}")
        if item.get("state") == "formal":
            ok, why = meta_ready(item, assets)
            if not ok:
                bad.append(f"元资产 {mid} 标着 formal，但准入不成立：{why}")
            if not item.get("admitted_at"):
                bad.append(f"元资产 {mid} 标着 formal 却没有 admitted_at")
        elif item.get("state") not in ("draft", "trial"):
            bad.append(f"元资产 {mid} 的状态不是三态之一：{item.get('state')}")
        for d in item.get("verified_domains", {}):
            if not any(a["domain"] == d for a in assets.values()):
                bad.append(f"元资产 {mid} 声称在 {d} 领域验证过，但领域资产账里没有这个领域")
    return bad


def check(root: Path = ROOT, registry: Path = REGISTRY) -> list:
    """账面一致性。门禁第 4 步用它：毫秒级，不跑任何用例。返回问题列表（空 = 通过）。"""
    bad = []
    data = load(registry)
    assets = data.get("assets", {})
    on_disk = {asset_id(p, root): p for p in contract_files(root)}

    for aid in sorted(set(assets) - set(on_disk)):
        bad.append(f"账上有、磁盘上没有：{aid}")
    for aid in sorted(set(on_disk) - set(assets)):
        bad.append(f"磁盘上有、账上没有（跑 scan 登记）：{aid}")

    for aid, asset in sorted(assets.items()):
        path = root / asset["path"]
        if not path.exists():
            continue
        real_cases = count_cases(path)
        if asset["cases"] != real_cases:
            bad.append(f"{aid} 的用例数账面 {asset['cases']} ≠ 实际 {real_cases}")
        for r in asset["runs"]:
            # 手改账本的常见手法：把 exit 改成 0 或把 passed 补满。两者必须自洽，否则不认
            if r["exit"] == 0 and r["total"] and r["passed"] != r["total"]:
                bad.append(f"{aid} 有一条 run 自称绿却没跑全（{r['passed']}/{r['total']}）")
            if r["exit"] != 0 and r["total"] and r["passed"] == r["total"]:
                bad.append(f"{aid} 有一条 run 判红却全过，判据被改过？")
        if asset["state"] == "formal":
            ok, why = admit_ready(asset)
            if not ok:
                bad.append(f"{aid} 标着 formal，但准入不成立：{why}")
            if not asset.get("admitted_at"):
                bad.append(f"{aid} 标着 formal 却没有 admitted_at")
        elif asset["state"] not in ("draft", "trial"):
            bad.append(f"{aid} 的状态不是三态之一：{asset['state']}")
        elif asset.get("admitted_at"):
            bad.append(f"{aid} 还没转正却写着 admitted_at")
    bad += meta_check(assets, meta_path_for(registry))
    return bad


def render_list(data: dict) -> str:
    lines = [f"{'资产':44} {'领域':5} {'状态':7} {'用例':4} {'最近3次':18}", "-" * 86]
    for aid, a in sorted(data["assets"].items(), key=lambda kv: (kv[1]["domain"], kv[0])):
        tail = [("绿" if r["exit"] == 0 else "红") for r in a["runs"][-3:]]
        lines.append(f"{aid:44} {a['domain']:5} {a['state']:7} {a['cases']:<4} {' '.join(tail) or '—':18}")
    formal = sum(1 for a in data["assets"].values() if a["state"] == "formal")
    lines.append(f"\n合计 {len(data['assets'])} 个资产：formal {formal} / "
                 f"trial {sum(1 for a in data['assets'].values() if a['state'] == 'trial')} / "
                 f"draft {sum(1 for a in data['assets'].values() if a['state'] == 'draft')}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="双循环资产仓库（契约用例 = 资产）")
    ap.add_argument("cmd", choices=["scan", "eval", "admit", "list", "detail", "rollback", "check",
                                    "meta-list", "meta-add", "meta-admit"])
    ap.add_argument("target", nargs="?", help="资产 id（detail / rollback 用）")
    ap.add_argument("--all", action="store_true", help="eval 时跑全部资产")
    ap.add_argument("--registry", default=str(REGISTRY))
    ap.add_argument("--id", dest="mid", help="meta-add 的元资产 id")
    ap.add_argument("--title", help="meta-add 的标题")
    ap.add_argument("--kind", help="meta-add 的类型：" + "/".join(META_KINDS))
    ap.add_argument("--domain", help="meta-add 的验证领域")
    ap.add_argument("--evidence", help="meta-add 的验证证据")
    args = ap.parse_args(argv)
    reg = Path(args.registry)

    if args.cmd == "scan":
        r = scan(registry=reg)
        print(f"[scan] 新增 {len(r['added'])} 个（draft），账面共 {r['total']} 个")
        for aid in r["added"]:
            print(f"  + {aid}")
        return 0
    if args.cmd == "eval":
        data = load(reg)
        targets = sorted(data["assets"]) if args.all else ([args.target] if args.target else [])
        if not targets:
            print("[eval] 要 --all 或指定资产 id", file=sys.stderr)
            return 2
        bad = 0
        for aid in targets:
            rec = evaluate(aid, registry=reg)
            mark = "绿" if rec["exit"] == 0 else "红"
            bad += 0 if rec["exit"] == 0 else 1
            print(f"[eval] {aid}: {mark} {rec['passed']}/{rec['total']} {rec['seconds']}s")
        return 0 if bad == 0 else 1
    if args.cmd == "admit":
        r = admit(registry=reg)
        print(f"[admit] 转正 {len(r['promoted'])} 个：{r['promoted']}")
        for aid, why in sorted(r["kept"].items()):
            print(f"  留观 {aid}：{why}")
        return 0
    if args.cmd == "list":
        print(render_list(load(reg)))
        return 0
    if args.cmd == "detail":
        data = load(reg)
        a = data["assets"].get(args.target or "")
        if not a:
            print(f"[detail] 没有 {args.target}", file=sys.stderr)
            return 2
        print(json.dumps(a, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "rollback":
        r = rollback(args.target or "", registry=reg)
        print(f"[rollback] {r['asset']} → state={r['restored_state']}，runs={r['runs']}")
        return 0
    if args.cmd == "meta-list":
        data = meta_load(meta_path_for(reg))
        if not data["meta"]:
            print("[meta] 还没有元资产")
        for mid, item in sorted(data["meta"].items()):
            doms = ", ".join(sorted(item["verified_domains"]))
            print(f"{mid:34} {item['kind']:14} {item['state']:7} 领域[{doms}]  {item['title']}")
        return 0
    if args.cmd == "meta-add":
        item = meta_add(args.mid or "", args.title or "", args.kind or "",
                        args.domain or "", args.evidence or "", meta_path_for(reg))
        print(f"[meta] 登记 {args.mid}：{len(item['verified_domains'])} 个领域已验证")
        return 0
    if args.cmd == "meta-admit":
        r = meta_admit(meta_path_for(reg), reg)
        print(f"[meta] 转正 {len(r['promoted'])} 个：{r['promoted']}")
        for mid, why in sorted(r["kept"].items()):
            print(f"  留观 {mid}：{why}")
        return 0

    problems = check(registry=reg)
    if problems:
        print("[check] 账面不一致：", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    data = load(reg)
    print(f"[check] 账面一致：{len(data['assets'])} 个资产，"
          f"formal {sum(1 for a in data['assets'].values() if a['state'] == 'formal')} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())
