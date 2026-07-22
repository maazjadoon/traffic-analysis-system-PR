# start_all.ps1 — Start PostgreSQL + Redis + Celery + FastAPI (no Docker needed)
# Run from the backend\ directory: .\start_all.ps1

$ROOT    = Split-Path $PSScriptRoot -Parent
$REDIS_EXE = "$ROOT\redis\redis-server.exe"
$REDIS_CLI = "$ROOT\redis\redis-cli.exe"
$PG_BIN    = "C:\Program Files\PostgreSQL\15\bin"

Write-Host ""
Write-Host "  Traffic Analysis — Local Startup" -ForegroundColor Cyan
Write-Host ""

# ── 1. PostgreSQL ─────────────────────────────────────────────────────────
Write-Host "  [1/3] PostgreSQL..." -ForegroundColor Yellow
$pgSvc = Get-Service -Name "postgresql*" -ErrorAction SilentlyContinue
if ($pgSvc -and $pgSvc.Status -eq "Running") {
    Write-Host "  [OK]   PostgreSQL already running" -ForegroundColor Green
} elseif ($pgSvc) {
    Start-Service $pgSvc.Name
    Start-Sleep 2
    Write-Host "  [OK]   PostgreSQL started" -ForegroundColor Green
} else {
    Write-Host "  [ERR]  PostgreSQL service not found! Install via winget first." -ForegroundColor Red
    exit 1
}

# ── 2. Redis ──────────────────────────────────────────────────────────────
Write-Host "  [2/3] Redis..." -ForegroundColor Yellow
$redisRunning = (& $REDIS_CLI ping 2>$null) -eq "PONG"
if ($redisRunning) {
    Write-Host "  [OK]   Redis already running" -ForegroundColor Green
} else {
    Start-Process -FilePath $REDIS_EXE `
        -ArgumentList "--port 6379 --maxmemory 512mb --maxmemory-policy allkeys-lru" `
        -WindowStyle Minimized
    Start-Sleep 2
    if ((& $REDIS_CLI ping 2>$null) -eq "PONG") {
        Write-Host "  [OK]   Redis started on port 6379" -ForegroundColor Green
    } else {
        Write-Host "  [ERR]  Redis failed to start!" -ForegroundColor Red
        exit 1
    }
}

# ── 3. Celery Worker ──────────────────────────────────────────────────────
Write-Host "  [3/3] Celery worker (RTX 4050 GPU + yolo11m)..." -ForegroundColor Yellow
Write-Host ""

$env:DATABASE_URL        = "postgresql+asyncpg://postgres:jadoon123@localhost:5433/traffic_db"
$env:SYNC_DATABASE_URL   = "postgresql://postgres:jadoon123@localhost:5433/traffic_db"
$env:REDIS_URL           = "redis://localhost:6379/0"
$env:YOLO_MODEL          = "yolo11m.pt"
$env:CONFIDENCE_THRESHOLD= "0.45"
$env:FRAME_STRIDE        = "2"
$env:TARGET_IMGSZ        = "640"
$env:UPLOAD_DIR          = "storage/videos"
$env:FIRST_FRAME_DIR     = "storage/frames"
$env:PYTHONPATH          = $PSScriptRoot

venv\Scripts\python.exe -m celery -A celery_worker.celery_app worker --loglevel=info --concurrency=1 --pool=solo

