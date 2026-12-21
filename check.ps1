$ErrorActionPreference = 'Stop'

Push-Location (Join-Path $PSScriptRoot 'backend')
try {
    uv run --locked python ../scripts/review_kernel.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run --locked python -m unittest discover -s ../scripts -p "test_*.py"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run --locked ruff check ../scripts/arch_governance.py ../scripts/review_kernel.py ../scripts/test_review_kernel.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run --locked ruff format --check ../scripts/arch_governance.py ../scripts/review_kernel.py ../scripts/test_review_kernel.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run --locked ruff check .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run --locked ruff format --check .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run --locked ty check
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run --locked pytest
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

Push-Location (Join-Path $PSScriptRoot 'frontend')
try {
    npm.cmd run check
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
