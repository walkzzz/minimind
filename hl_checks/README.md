# hl-loop 评分器：契约、判据与本地/CI 用法

这套东西的作用：把「这个仓库改得更好还是更坏」变成**机器可判的分数**，
而不是靠手感。核心规则只有一条 —— **分数上升才保留改动，不上升就回滚**。

## 目录

```
hl.config.json              评分器契约（checks / holdout / snapshot.ignore / budget）
hl_tests/                   主评分器（秒级、CPU、小配置）+ integration/ 拼装与入口脚本契约
hl_tests/holdout/           验真集：全程不参与调参，只在收尾跑一次
hl_checks/lint_count.py     静态债计数器（把 ruff 发现条数打成单个整数）
hl_checks/check_doc_numbers.py 文档数字门禁（文档写死的数必须等于 .csiv 里记录的度量）
hl_checks/check_script_isomorphism.py 训练入口脚本同构对账（三份拷贝的公共骨架不许只改一份）
hl_checks/dual_assets.py    资产仓库：把契约用例当资产，draft → trial → formal 三态 + 准入 +
                            回滚；账本在 .dual/assets.json（入库），快照本地产物
.dual/assets.json           资产账：每个契约用例的领域、状态、连续绿次数、版本快照
.dual/meta.json             元资产账（外层循环）：类型、验证领域与证据、准入状态
hl_checks/gate_steps.json   门禁步骤的单一事实源（本地 ps1 与 CI yml 都以它为准）
hl_checks/run_gate.ps1      Windows 一键门禁
hl_checks/run_gate_steps.py 按 gate_steps.json 跑门禁，并把每次运行写进 .csiv/gate_runs.jsonl
hl_tests/test_gate_parity.py 钉住「三处门禁定义不漂移」
requirements-dev.txt        门禁依赖（torch 需单独从 cpu 索引装）
.hl/                        运行状态：score.json / state.json / ledger.jsonl / best 快照 / NOTES.md
```

## 判据清单（权重一旦定下不许随轮次改）

| id | 权重 | 判据 |
|---|---|---|
| compile | 3 | `compileall` 全仓通过 |
| model_invariants | 4 | 18 条形状/因果性/KV 缓存/LoRA/MoE/RoPE/RMSNorm 不变量 |
| math_sandbox | 2 | `safe_math_eval` 对 13 类病态输入必须抛 `ValueError` |
| logits_keep | 2 | `logits_to_keep` 截尾 logits 与 `labels` 必须共存且损失落在尾部窗口 |
| cache_labels | 2 | `labels` 与 KV 缓存/单 token 输入同用时必须报错，不能静默 nan |
| rep_cap | 2 | `rep_penalty` 的 `cap` 只作上限，未触顶时与 `cap` 无关 |
| pretrain_labels | 2 | `PretrainDataset` 按**位置**掩码填充，不误伤 unk（本 tokenizer 里 unk==pad==0） |
| sft_supervision | 2 | 真实 tokenizer 下 SFT/DPO 监督区间精确等于 assistant 回复 |
| toolcall_parse | 2 | `<tool_call>` 的 `arguments` 不得被双重编码 |
| lint | 0（失败罚 1） | ruff 发现数 ≤ 93 |

分数 = Σ(通过的权重) − Σ(失败的罚分)。满分 21。

## 本地跑

```powershell
# 一键门禁（不跑 holdout）
powershell -File hl_checks/run_gate.ps1

# 或者手工
python -m pytest hl_tests -q -p no:cacheprovider --ignore=hl_tests/holdout
python hl_checks/lint_count.py      # 应 ≤ 93
```

### 资产仓库（双循环口径：契约用例 = 资产）

用例和「谁在保护哪个模块」之间要有一本账，否则「这条契约还算不算有效资产」只能靠人记。
`hl_checks/dual_assets.py` 就是这本账，判据**只有 pytest 退出码**：

```powershell
python hl_checks/dual_assets.py scan           # 扫磁盘 → 新契约登记为 draft（未登记领域的文件直接拒绝）
python hl_checks/dual_assets.py eval --all     # 跑一遍，记一次 run（红就是红，绿就是绿）
python hl_checks/dual_assets.py admit          # 尾部连续 3 次全绿 + 场景数 ≥3 → formal（转正前打快照）
python hl_checks/dual_assets.py list           # 看账
python hl_checks/dual_assets.py rollback <id>  # 回到上一版（默认动作）
python hl_checks/dual_assets.py check          # 账面一致性，毫秒级，门禁第 4 步用它
```

元资产（外层循环：跨领域提炼出来的方法），准入比领域资产更严——**≥2 个不同领域**验证过，
且每个领域必须已经有正式域资产（不许拿空领域凑数），证据不许为空：

```powershell
python hl_checks/dual_assets.py meta-add --id <id> --title "<标题>" --kind meta-skill \
    --domain <领域> --evidence "<这次在哪个用例里被验证过>"
python hl_checks/dual_assets.py meta-admit     # 达标 → formal
python hl_checks/dual_assets.py meta-list
```

三态的含义很硬：`draft` 跑绿一次只进 `trial`（**不许说「已验证」**），`formal` 才是本仓库的资产。
`check` 会抓「手把 state 改成 formal 但记录不够」「exit 与 passed/total 不自洽」
「账上有磁盘上没有（或反过来）」「用例数过期」四类手改。

要跑完整 hl-loop 迭代（打分 / 快照 / 回滚 / 验真），需要 skill 自带脚本：

```powershell
$sk = "$env:USERPROFILE\...\user_skills\hl-loop\scripts"
python "$sk\hl_eval.py"   --root .
python "$sk\hl_round.py"  --root . snapshot
python "$sk\hl_round.py"  --root . check --apply
python "$sk\hl_round.py"  --root . holdout
```

## CI

`.github/workflows/hl-gate.yml`：push / PR 时按 `gate_steps.json` 跑**五道门**（不变量 / 静态债 / 文档数字 / 资产账面 / 训练脚本同构），
**故意排除 `hl_tests/holdout`** —— 它只在本地收尾时用一次，进 CI 就变成被天天看过的评测集。

这条 md 里没有「三道门」的说法了——步数以 `gate_steps.json` 为准，加一步就必须三处同时接上。

门禁有三处表达，靠 `hl_checks/gate_steps.json` 做单一事实源：`run_gate.ps1`（本地手动）、
`hl-gate.yml`（CI）、`run_gate_steps.py`（留痕）。`hl_tests/test_gate_parity.py` 钉住三件事：
pytest 命令逐字一致、静态债预算只有一个数、holdout 两处都排除。已做反证——改一处预算，用例立刻红。

**本地跑过不等于 CI 跑过**。要留痕用：

```powershell
python hl_checks/run_gate_steps.py          # 逐步跑 + 追加 .csiv/gate_runs.jsonl
```

记录里 `runner=local-manual`，本地统计写 `state.json` 的 `local_gate_runs`；
它**故意不写 `gate_hits`**（那是 CI 拦截口径），避免拿本地手跑冒充「有拦截数据」。

## 加一条新 check 的三条硬要求

1. **必须机器可判**：命令退出码，或 stdout 里能解析的数字。不许用 LLM 打分。
2. **必须秒～分钟级**：一个 check 超过 10 分钟，放 holdout 或人工档。
3. **必须可证伪**：写之前先用探针确认「当前的代码真的会红」。加一条永远绿的 check 只是自欺。

改 `hl.config.json` 或测试文件等于改评分器：hl-loop 会因配置哈希变化拒绝继续，
需要显式 `--allow-config-change`，并在 `.hl/NOTES.md` 写清「为什么改、新判据从哪来、分数是否可比」。

## 与 csiv-runtime 的对接（测试分层体检）

hl-loop 管「改得更好还是更坏」，管不了「测试形状对不对」。后者交给 csiv-runtime 的
`structure.assess`——它只吃一份实测分层数据，不猜：

```powershell
python hl_checks/make_layers.py                                  # 实测 → .csiv/layers.json
python -m csiv_runtime ask "测试分层怎么样" --project .           # 判决 + 账本哈希
```

`make_layers.py` 的口径写死可复算：count 取 `pytest --collect-only` 的行数，
minutes 是实跑墙钟，asserts 用 `ast` 数测试文件里的 `assert` 语句。
unit = `hl_tests` 顶层（单件契约）、api = `hl_tests/integration`（拼装与入口脚本契约）；
本仓库没有 e2e 层（不起服务、不跑完整训练脚本），就如实写 0，不拿别层用例去凑。

<!-- doc-numbers
# 机器可读块：由 hl_checks/check_doc_numbers.py 比对 .csiv 里已记录的度量。
# 这一份 DI 文档的正文数字（覆盖率/密度/H）也必须与真值一致，否则「块对、表错」照样红。
cases: 221
asserts: 489
density: 2.2127
c: 0.6259
d: 1.4415
H: 0.2843
tfb: 0.5752
static_debt: 93
-->

**注意**：发布前门禁（`ask "这个仓库能不能发"`）需要七维观测 `{p,c,d,e,tau,tfb,f}`。
这七个数不能手填，用脚本实测：

```powershell
python hl_checks/make_observation.py            # 三个命令跑一遍，落 .csiv/observation.json，并把样本追加进 .csiv/metrics.json
python -m csiv_runtime ask "这个仓库能不能发" --project . --risk internal
python -m csiv_runtime ask "逃逸率怎么样" --project .        # 读 .csiv/issues.jsonl
```

口径（脚本里写死，可复算，不靠估）：

| 维度 | 取数方式 | 当前实测 |
|---|---|---|
| `p` 通过率 | junit xml 里 passed ÷ 收集数 | 1.0 |
| `c` 覆盖率 | `coverage run` 的 covered ÷ statements（source = model/dataset/trainer/scripts） | 0.6259（**62.59%**） |
| 断言密度 | Σ assert ÷ 用例数（`make_layers.py` 用 `ast` 数） | 2.213（489 / 221） |
| `d` 缺陷密度 | 台账条目 ÷ 被测源码千行（非空非注释行） | 1.44 /kloc |
| `e` 逃逸率 | post-release ÷ 已标阶段（未标的不进分母） | 0.0（从未发布，见下） |
| `H` 健康度 | 七个维度按 `csiv_runtime` 的权重合成（不另设阈值） | 0.2843（healthy） |
| `tau` 修复时长 | 每条 fixed_at − found_at 的小时均值 | 0.047 h |
| `tfb` 反馈时长 | 门禁用例实跑墙钟（分钟） | 0.575 min（随机器冷热在 0.2~0.8 间波动，别当趋势读） |
| `f` flaky 率 | 连跑两遍结果不一致的用例 ÷ 总数 | 0.0 |

`.csiv/issues.jsonl` 是缺陷台账，一行一条：`id / title / module / check / severity / impact /
found_phase(pre-release|post-release) / found_at / fixed_at / repro / evidence`。
`found_phase` 决定 `e` 的分母，`found_at`/`fixed_at` 决定 `tau`——**这三样是唯一不能事后补造的字段**，
所以新缺陷发现当天就要写进去，别等复盘时凭记忆填。

**两个必须说明的读数**：

- `e = 0` 是**定义性**结果，不是质量结论：本项目从未发布，没有任何 post-release 发现。
  一旦发布，第一批线上缺陷会立刻把它拉起来；在那之前它不提供信息量。
- `c = 0.6259` 已过 60% 准入线（仍不是质量结论）（准出口径要求 60%）：hl_tests 钉的是不变量（形状、异常、掩码、编码），不是全量分支覆盖。
  健康度算子给的处置是「补变更分支的断言，而不是刷全量历史覆盖率」——这条别读反。
  低的那部分集中在还没被盖住的入口脚本（ppo/agent/tokenizer 等）与 `scripts/{serve_openai_api,web_demo}`。


