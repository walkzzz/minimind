# hl-loop 本地一键门禁（不跑 holdout —— 它只在收尾时用一次）
# 用法： powershell -NoProfile -File hl_checks/run_gate.ps1
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

$budget = 93
Write-Host "步骤 1/5：数值与数据管线不变量（hl_tests，排除 holdout）"
python -m pytest hl_tests -q -p no:cacheprovider --ignore=hl_tests/holdout
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL: 不变量变红，说明有真实回归，不要提交。" -ForegroundColor Red
    Pop-Location
    exit 1
}

Write-Host "步骤 2/5：静态债（ruff 发现数 <= $budget）"
$raw = python hl_checks/lint_count.py
$n = $raw.Trim()
Write-Host "      ruff findings: $n / $budget"
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL: 静态债计数器本身跑挂了，先看 lint_count.py。" -ForegroundColor Red
    Pop-Location
    exit 1
}
if ([int]$n -gt $budget) {
    Write-Host "FAIL: 静态债超出预算，先修再提交（阈值在 hl.config.json 的 lint 判据里）。" -ForegroundColor Red
    Pop-Location
    exit 1
}

Write-Host "步骤 3/5：文档数字（文档里写死的数必须等于已记录度量）"
python hl_checks/check_doc_numbers.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL: 文档数字与实测不一致（改文档或改正度量，不许各说各话）。" -ForegroundColor Red
    Pop-Location
    exit 1
}

Write-Host "步骤 4/5：资产账面（契约用例的三态与准入不许手改）"
python hl_checks/dual_assets.py check
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL: 资产账面与磁盘不一致，或有人把 draft 手改成 formal。先跑 scan / admit 再说。" -ForegroundColor Red
    Pop-Location
    exit 1
}

Write-Host "步骤 5/5：训练入口脚本同构对账（三份拷贝的公共骨架不许只改一份）"
python hl_checks/check_script_isomorphism.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL: 三份训练脚本的公共骨架漂移了（或改了骨架却没更新 FEATURES）。逐项差异见上面表格。" -ForegroundColor Red
    Pop-Location
    exit 1
}

Write-Host "PASS: 门禁通过。" -ForegroundColor Green
Pop-Location
