# Launch the Drawing OCR Training Studio server from the studio root.
# Usage: powershell -ExecutionPolicy Bypass -File scripts/run.ps1
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root 'backend\.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    Write-Error "Virtual environment not found. Run scripts/setup.ps1 first."
}
Set-Location $Root
& $Python run.py