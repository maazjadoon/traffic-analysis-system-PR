from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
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
        from app.models.models import Video, DrawnPath, Vehicle, Trajectory, PathCrossing, PathFlow
        await conn.run_sync(Base.metadata.create_all)
    print("[FastAPI] Bootstrap: Database tables ready.")

@app.get("/")
async def root():
    return {"message": "Traffic Analysis System API is active. Access /docs for swagger specifications."}
