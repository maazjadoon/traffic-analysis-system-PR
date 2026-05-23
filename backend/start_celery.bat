@echo off
REM ──────────────────────────────────────────────────────────────────────────
REM  start_celery.bat  —  Start Celery worker for Traffic Analysis System
REM
REM  Prerequisites (run from the backend\ directory):
REM    1. venv\Scripts\activate  (or your virtualenv)
REM    2. PostgreSQL must be running on localhost:5432
REM    3. Redis must be running on localhost:6379
REM       Start Redis:  docker run -d -p 6379:6379 redis:7-alpine
REM ──────────────────────────────────────────────────────────────────────────

REM Set environment variables for local development
set DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/traffic_db
set SYNC_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/traffic_db
set REDIS_URL=redis://localhost:6379/0
set YOLO_MODEL=yolov8m.pt
set CONFIDENCE_THRESHOLD=0.45
set FRAME_STRIDE=2
set UPLOAD_DIR=storage/videos
set FIRST_FRAME_DIR=storage/frames
set PYTHONPATH=%~dp0

echo.
echo  ╔══════════════════════════════════════════════════════════╗
echo  ║        OmniTraffic — Celery Worker Startup               ║
echo  ║  Broker : %REDIS_URL%                      ║
echo  ║  Stride : Every %FRAME_STRIDE% frames (override: set FRAME_STRIDE=N) ║
echo  ╚══════════════════════════════════════════════════════════╝
echo.

REM Activate venv if it exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    echo  [OK] Virtualenv activated
) else (
    echo  [WARN] No venv found, using system Python
)

echo  [>>] Starting Celery worker with 1 concurrent process...
echo       Press Ctrl+C to stop.
echo.

celery -A celery_worker.celery_app worker --loglevel=info --concurrency=1 --pool=solo
