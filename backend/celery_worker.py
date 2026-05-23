import os
import gc
import torch
from celery import Celery
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.ai.pipeline import TrafficPipeline

# Initialize Celery app
celery_app = Celery(
    "traffic_tasks",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL
)

# Celery Configurations
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600, # Max 1 hour per video
)

# Synchronous DB engine helper for background workers
sync_engine = create_engine(settings.SYNC_DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=sync_engine)

@celery_app.task(name="tasks.process_video", bind=True)
def process_video_task(self, video_id: str, stride: int = None):
    """
    Asynchronous task to execute the full object detection, 
    tracking, and gate crossing calculations.
    """
    print(f"[Celery] Received task for video: {video_id}, stride={stride}")
    # Use provided stride or fall back to config default
    effective_stride = stride if stride is not None else settings.FRAME_STRIDE
    
    db = SessionLocal()
    try:
        # 1. Fetch Video Metadata from DB
        query = text("SELECT id, filepath, filename FROM videos WHERE id = :id")
        video_row = db.execute(
            query, 
            {"id": video_id}
        ).fetchone()
        
        if not video_row:
            error_msg = f"Video ID {video_id} not found in database."
            print(f"[Celery Error] {error_msg}")
            return {"status": "failed", "error": error_msg}
            
        video_path = video_row[1]
        
        # 2. Update status in Redis
        # (The pipeline also manages progress updates internally)
        redis_key = f"video:status:{video_id}"
        from redis import Redis
        r_client = Redis.from_url(settings.REDIS_URL)
        r_client.hset(redis_key, mapping={
            "status": "processing",
            "progress_pct": 0.0,
            "current_frame": 0,
            "total_frames": 0
        })
        
        # 3. Instantiate and run pipeline
        pipeline = TrafficPipeline(video_id=video_id, db_session=db)
        
        # Process video with configured frame stride
        result = pipeline.process(video_path, stride=effective_stride)
        
        print(f"[Celery] Completed task for video: {video_id}. Summary: {result}")
        return {"status": "done", "metrics": result}
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[Celery Task Exception] Failed to process video {video_id}: {str(e)}")
        # Pipeline class catches interior failures, but we wrap here as secondary protection
        try:
            db.rollback()  # Roll back any aborted transaction state
            db.execute(text("UPDATE videos SET status = 'failed' WHERE id = :id"), {"id": video_id})
            db.commit()
        except Exception as db_err:
            print(f"[Celery DB Fail-Safe Exception] {str(db_err)}")
            
        return {"status": "failed", "error": str(e)}
        
    finally:
        db.close()
        # Release system and graphics memory resources immediately
        torch.cuda.empty_cache()
        gc.collect()
        print(f"[Celery] Cleaned memory pools for task execution: {video_id}")
