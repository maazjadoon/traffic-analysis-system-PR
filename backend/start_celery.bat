@echo off
REM ──────────────────────────────────────────────────────────────────────────
REM  start_celery.bat  —  Start Celery worker for Traffic Analysis System
REM ──────────────────────────────────────────────────────────────────────────

set DATABASE_URL=postgresql+asyncpg://postgres:jadoon123@localhost:5433/traffic_db
set SYNC_DATABASE_URL=postgresql://postgres:jadoon123@localhost:5433/traffic_db
set REDIS_URL=redis://localhost:6379/0
set YOLO_MODEL=yolo11m.pt
set CONFIDENCE_THRESHOLD=0.45
set FRAME_STRIDE=2
set UPLOAD_DIR=storage/videos
set FIRST_FRAME_DIR=storage/frames
set PYTHONPATH=%~dp0

set VENV_PYTHON=D:\Labs\ANN\venv3.10\Scripts\python.exe

if not exist "%VENV_PYTHON%" (
    if exist "%~dp0..\..\venv3.10\Scripts\python.exe" (
        set VENV_PYTHON=%~dp0..\..\venv3.10\Scripts\python.exe
    ) else (
        set VENV_PYTHON=python
    )
)

echo.
echo  ╔══════════════════════════════════════════════════════════╗
echo  ║        OmniTraffic — Celery Worker Startup               ║
echo  ║  DB Port: 5433 (PostgreSQL)                              ║
echo  ║  Broker : %REDIS_URL%                      ║
echo  ║  Python : %VENV_PYTHON%               ║
echo  ╚══════════════════════════════════════════════════════════╝
echo.

"%VENV_PYTHON%" -m celery -A celery_worker.celery_app worker --loglevel=info --concurrency=1 --pool=solo
