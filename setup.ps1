$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!(Test-Path '.venv\Scripts\python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE) { throw 'Virtual environment creation failed' }
}
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
try {
    $env:TEMP = Join-Path $PSScriptRoot '.venv\tmp'
    $env:TMP = $env:TEMP
    New-Item -ItemType Directory -Force $env:TEMP | Out-Null
    & .\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
    if ($LASTEXITCODE) { throw 'Dependency installation failed' }
    & .\.venv\Scripts\python.exe rocket.py check
    if ($LASTEXITCODE) { throw 'Environment check failed' }
} finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
}
