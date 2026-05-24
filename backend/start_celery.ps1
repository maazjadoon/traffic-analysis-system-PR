# ──────────────────────────────────────────────────────────────────────────
#  start_celery.ps1  —  Start Celery worker for Traffic Analysis System
#
#  Run from the backend\ directory in PowerShell:
#    .\start_celery.ps1
#
#  Prerequisites:
#    - Redis running on localhost:6379
#        Quick start: docker run -d -p 6379:6379 redis:7-alpine
#    - PostgreSQL running on localhost:5432
#    - Python packages installed (pip install -r requirements.txt)
# ──────────────────────────────────────────────────────────────────────────

$env:DATABASE_URL        = "postgresql+asyncpg://postgres:postgres@localhost:5432/traffic_db"
$env:SYNC_DATABASE_URL   = "postgresql://postgres:postgres@localhost:5432/traffic_db"
$env:REDIS_URL           = "redis://localhost:6379/0"
$env:YOLO_MODEL          = "yolo11m.pt"
$env:CONFIDENCE_THRESHOLD= "0.45"
$env:FRAME_STRIDE        = "2"
$env:TARGET_IMGSZ        = "640"
$env:UPLOAD_DIR          = "storage/videos"
$env:FIRST_FRAME_DIR     = "storage/frames"
$env:PYTHONPATH          = $PSScriptRoot

Write-Host ""
Write-Host "  OmniTraffic - Celery Worker" -ForegroundColor Cyan
Write-Host "  Broker : $env:REDIS_URL" -ForegroundColor Gray
Write-Host "  DB     : localhost:5432/traffic_db" -ForegroundColor Gray
Write-Host ""

# Activate virtualenv if present
$venvActivate = Join-Path $PSScriptRoot "venv\Scripts\Activate.ps1"
if (Test-Path $venvActivate) {
    Write-Host "  [OK] Activating virtualenv..." -ForegroundColor Green
    & $venvActivate
} else {
    Write-Host "  [WARN] No venv found, using system Python" -ForegroundColor Yellow
}

Write-Host "  [>>] Starting worker (Ctrl+C to stop)..." -ForegroundColor Cyan
Write-Host ""

# --pool=solo avoids multiprocessing issues on Windows
celery -A celery_worker.celery_app worker --loglevel=info --concurrency=1 --pool=solo
