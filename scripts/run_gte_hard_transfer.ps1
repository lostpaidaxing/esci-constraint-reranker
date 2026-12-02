$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1')
foreach ($group in 'hard50', 'ordinary') {
    if (Test-Path "results/runs/v2_gte_${group}_seed42/completion.json") { continue }
    & .\.venv\Scripts\python.exe -u -m esci.train --config "configs/v2_gte_${group}_3060.yaml"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& .\.venv\Scripts\python.exe -u scripts/report_gte_hard_transfer.py
exit $LASTEXITCODE
