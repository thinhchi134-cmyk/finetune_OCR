# One-time setup: create the isolated venv, install backend + frontend deps, build UI.
# Usage: powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path 'backend\.venv\Scripts\python.exe')) {
    python -m venv backend\.venv
}
$Py = 'backend\.venv\Scripts\python.exe'
& $Py -m pip install --upgrade pip
& $Py -m pip install fastapi 'uvicorn[standard]' sqlalchemy python-multipart pillow numpy opencv-python-headless pytest httpx

Push-Location frontend
npm install
npm run build
Pop-Location

Write-Host 'Setup complete. Start the server with scripts/run.ps1 or: backend\.venv\Scripts\python.exe run.py'