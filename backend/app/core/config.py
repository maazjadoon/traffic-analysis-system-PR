import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Traffic Analysis System"
    API_V1_STR: str = "/api"
    
    # Database
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", 
        "postgresql+asyncpg://postgres:jadoon123@localhost:5433/traffic_db"
    )
    SYNC_DATABASE_URL: str = os.getenv(
        "SYNC_DATABASE_URL", 
        "postgresql://postgres:jadoon123@localhost:5433/traffic_db"
    )
    
    # Redis & Celery
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    
    # AI Settings
    YOLO_MODEL: str = os.getenv("YOLO_MODEL", "yolo11m.pt")  # medium model — better recall on bikes/motos
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))
    FRAME_STRIDE: int = int(os.getenv("FRAME_STRIDE", "2"))   # processes every Nth frame
    TARGET_IMGSZ: int = int(os.getenv("TARGET_IMGSZ", "640")) # resize frames to this max dimension before AI inference
    BYTE_TRACK_THRESH: float = float(os.getenv("BYTE_TRACK_THRESH", "0.45"))
    BYTE_MATCH_THRESH: float = float(os.getenv("BYTE_MATCH_THRESH", "0.8"))
    
    # Storage
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "storage/videos")
    FIRST_FRAME_DIR: str = os.getenv("FIRST_FRAME_DIR", "storage/frames")

    class Config:
        case_sensitive = True

settings = Settings()

# Ensure storage directories exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.FIRST_FRAME_DIR, exist_ok=True)
