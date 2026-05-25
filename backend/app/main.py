from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from app.core.config import settings
from app.core.database import Base, engine
from app.api.routes.analytics import router as analytics_router

app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Set up CORS middleware so frontend React client can easily fetch APIs
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include endpoint routes
app.include_router(analytics_router, prefix="/api")

@app.on_event("startup")
async def startup_event():
    """Automated database bootstrap logic to create tables if they do not exist."""
    print("[FastAPI] Bootstrap: Creating database tables if missing...")
    async with engine.begin() as conn:
        # Import models so Base metadata is aware of tables
        from app.models.models import (
            Video, DrawnPath, Vehicle, Trajectory, PathCrossing, PathFlow,
            VehicleSpeed, LaneQueueState, TrafficForecast, TrajectoryHeatmap
        )
        await conn.run_sync(Base.metadata.create_all)
        
        # Run dynamic column migrations for existing PostgreSQL tables
        print("[FastAPI] Bootstrap: Checking and running column migrations...")
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto;"))
        await conn.execute(text("ALTER TABLE vehicle_speed DROP COLUMN IF EXISTS id;"))
        await conn.execute(text("ALTER TABLE vehicle_speed ADD COLUMN id UUID PRIMARY KEY DEFAULT gen_random_uuid();"))
        await conn.execute(text("ALTER TABLE lane_queue_state DROP COLUMN IF EXISTS id;"))
        await conn.execute(text("ALTER TABLE lane_queue_state ADD COLUMN id UUID PRIMARY KEY DEFAULT gen_random_uuid();"))
        await conn.execute(text("ALTER TABLE traffic_forecast DROP COLUMN IF EXISTS id;"))
        await conn.execute(text("ALTER TABLE traffic_forecast ADD COLUMN id UUID PRIMARY KEY DEFAULT gen_random_uuid();"))
        await conn.execute(text("ALTER TABLE trajectory_heatmap DROP COLUMN IF EXISTS id;"))
        await conn.execute(text("ALTER TABLE trajectory_heatmap ADD COLUMN id UUID PRIMARY KEY DEFAULT gen_random_uuid();"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS is_live BOOLEAN DEFAULT FALSE;"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS model_size INTEGER DEFAULT 640;"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS confidence_threshold DOUBLE PRECISION DEFAULT 0.45;"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS frame_skip BOOLEAN DEFAULT TRUE;"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS model_choice VARCHAR(50) DEFAULT 'yolo11s';"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS use_sahi BOOLEAN DEFAULT FALSE;"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS sahi_slice_size INTEGER DEFAULT 640;"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS sahi_overlap_ratio DOUBLE PRECISION DEFAULT 0.2;"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS sahi_target_classes VARCHAR(255) DEFAULT 'motorcycle,bicycle,pedestrian';"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS sahi_frame_interval INTEGER DEFAULT 2;"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS sahi_tiles_processed INTEGER DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS sahi_extra_detections INTEGER DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS avg_sahi_overhead_ms DOUBLE PRECISION DEFAULT 0.0;"))
        await conn.execute(text("ALTER TABLE drawn_paths ADD COLUMN IF NOT EXISTS is_polygon BOOLEAN DEFAULT FALSE;"))
        
    print("[FastAPI] Bootstrap: Database tables ready.")
    
    try:
        from app.ai.workers import start_all_background_workers
        start_all_background_workers()
        print("[FastAPI] Bootstrap: Successfully started OmniTraffic background intelligence workers.")
    except Exception as worker_err:
        print(f"[FastAPI Bootstrap Warning] Failed to launch background workers: {worker_err}")

@app.get("/")
async def root():
    return {"message": "Traffic Analysis System API is active. Access /docs for swagger specifications."}
