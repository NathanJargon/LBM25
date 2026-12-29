# Starts both the LBM25 Python API (port 8000) and the React/Vite Web Explorer (port 5173).
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $root "lbm25_thesis\.venv\Scripts\python.exe"

if (-not (Test-Path $pythonExe)) {
    Write-Error "Python venv not found at $pythonExe"
    exit 1
}

Write-Host "Starting LBM25 FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process -FilePath $pythonExe `
    -ArgumentList "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory (Join-Path $root "lbm25_thesis") `
    -WindowStyle Minimized

Write-Host "Starting LBM25 Web UI on http://localhost:5173 ..." -ForegroundColor Green
Set-Location $root
npm run dev
