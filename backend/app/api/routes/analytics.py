import os
import gc
import csv
import io
import cv2
import uuid
import time
import redis
import numpy as np
import torch
from datetime import datetime
from typing import List, Optional, Generator
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from fastapi.responses import StreamingResponse, FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text, create_engine
from sqlalchemy.orm import sessionmaker
from app.core.database import get_db
from app.core.config import settings
from app.schemas.schemas import (
    VideoUploadResponse,
    VideoStatusResponse,
    SavePathsRequest,
    SavePathsResponse,
    SavedPathResponse,
    TrackingDataResponse,
    VehicleTrackData,
    TrajectoryPoint,
    PathStatsResponse,
    PathStats,
    ClassBreakdown,
    AnalyticsResponse,
    IntersectionCongestion,
    BusiestPath
)

router = APIRouter()
redis_client = redis.from_url(settings.REDIS_URL)

# Synchronous engine used by the streaming detection endpoint (runs outside async context)
_sync_engine = create_engine(settings.SYNC_DATABASE_URL, pool_pre_ping=True)
_SyncSession = sessionmaker(autocommit=False, autoflush=False, bind=_sync_engine)

# ---------------------------------------------------------------------------
# Real-Time MJPEG Streaming Detection Helper
# ---------------------------------------------------------------------------

def _draw_hud_overlay(
    frame: np.ndarray,
    active_count: int,
    unique_count: int,
    crossing_counts: dict,
    paths: list,
    fps: float,
    frame_no: int,
) -> np.ndarray:
    """Draw a compact dark-glass HUD scaled proportionally to the frame resolution."""
    h, w = frame.shape[:2]

    # UI scale: base reference is 640×360.  Wider-but-shorter frames (e.g. 640×232)
    # are bounded by the height axis so the HUD doesn't eat the view.
    ui_scale = min(w / 640.0, h / 360.0, 1.0)
    font_s  = max(0.30, round(0.40 * ui_scale, 2))
    line_h  = max(13, int(18 * ui_scale))

    # ── Top-left: stream info badge ──────────────────────────────────────────
    badge_txt = f"LIVE | Fr {frame_no} | {fps:.0f}fps"
    (bw, bh), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, font_s, 1)
    overlay = frame.copy()
    cv2.rectangle(overlay, (4, 4), (bw + 18, bh + 12), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    dot_x, dot_y = 12, 4 + bh // 2 + 5
    pulse_r = max(3, int((4 + abs(np.sin(frame_no * 0.15))) * ui_scale))
    cv2.circle(frame, (dot_x, dot_y), pulse_r, (60, 60, 240), -1)
    cv2.putText(frame, badge_txt, (dot_x + pulse_r + 4, dot_y + 4),
                cv2.FONT_HERSHEY_SIMPLEX, font_s, (220, 220, 220), 1, cv2.LINE_AA)

    # ── Top-right: Counting HUD panel ────────────────────────────────────────
    hud_lines = []
    if paths:
        for p in paths:
            p_id  = p["id"]
            cnt   = crossing_counts.get(str(p_id), {"A_TO_B": 0, "B_TO_A": 0})
            dir_a = (p.get("dir_a") or "A→B")[:7]   # truncate long labels
            dir_b = (p.get("dir_b") or "B→A")[:7]
            hud_lines.append(f"[{p['label']}]")
            hud_lines.append(f" {dir_a}:{cnt['A_TO_B']}  {dir_b}:{cnt['B_TO_A']}")
    else:
        hud_lines.append(f"InFr:{active_count}  Uniq:{unique_count}")

    panel_w = min(int(190 * ui_scale), w // 3)
    panel_h = 20 + len(hud_lines) * line_h + 4
    px1 = w - panel_w - 5
    py1 = 4
    px2 = w - 5
    py2 = min(py1 + panel_h, h - 4)

    ov2 = frame.copy()
    cv2.rectangle(ov2, (px1, py1), (px2, py2), (8, 12, 28), -1)
    cv2.rectangle(ov2, (px1, py1), (px2, py2), (110, 70, 210), 1)
    cv2.addWeighted(ov2, 0.78, frame, 0.22, 0, frame)

    cv2.putText(frame, "AI TRAFFIC", (px1 + 5, py1 + 13),
                cv2.FONT_HERSHEY_SIMPLEX, font_s, (170, 130, 255), 1, cv2.LINE_AA)
    cv2.line(frame, (px1 + 4, py1 + 17), (px2 - 4, py1 + 17), (80, 60, 130), 1)

    for i, line in enumerate(hud_lines):
        color = (0, 255, 200) if not line.startswith(" ") else (180, 180, 180)
        y_pos = py1 + 20 + (i + 1) * line_h
        if y_pos < py2 - 1:
            cv2.putText(frame, line, (px1 + 5, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, font_s, color, 1, cv2.LINE_AA)

    return frame



def _stream_detection_frames(video_id: str) -> Generator[bytes, None, None]:
    """
    Generator that runs YOLOv8 + ByteTrack on each video frame and yields
    annotated JPEG bytes in multipart/x-mixed-replace format.
    """
    from ultralytics import YOLO
    import supervision as sv
    from app.ai.tracker import TrafficTracker
    from app.ai.line_cross import LineCrossingDetector
    from app.ai.preprocess import preprocess_frame

    db = _SyncSession()

    try:
        # ── Fetch video metadata ──────────────────────────────────────────────
        row = db.execute(
            text("SELECT filepath FROM videos WHERE id = :id"),
            {"id": video_id}
        ).fetchone()
        if not row:
            return

        video_path = row[0]
        if not os.path.exists(video_path):
            return

        # ── Load drawn paths (gates) ──────────────────────────────────────────
        path_rows = db.execute(
            text("SELECT id, label, coordinates, direction_a_label, direction_b_label "
                 "FROM drawn_paths WHERE video_id = :vid"),
            {"vid": video_id}
        ).fetchall()

        paths = []
        for pr in path_rows:
            coords = pr[2]
            if isinstance(coords, str):
                import json
                coords = json.loads(coords)
            paths.append({
                "id": pr[0],
                "label": pr[1],
                "coordinates": coords,
                "dir_a": pr[3],
                "dir_b": pr[4],
            })

    finally:
        db.close()

    # ── AI model & tracker init ───────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(settings.YOLO_MODEL)
    tracker = TrafficTracker()
    crossing_detector = LineCrossingDetector(debounce_frames=30)
    # supervision v0.14: BoxAnnotator.annotate() accepts labels= directly.
    # LabelAnnotator was added in later versions — do NOT use it here.
    # thickness=1 / text_scale=0.4 tuned for 640p output.
    box_annotator = sv.BoxAnnotator(thickness=1, text_scale=0.4, text_thickness=1)

    # COCO 80-class vehicle IDs (0-indexed). bicycle=1, NOT 6 (6=train).
    vehicle_class_ids = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck
    default_classes = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    vehicle_names = {"car", "motorcycle", "bus", "truck", "bicycle", "rickshaw", "auto", "tractor", "vehicle"}

    # Per-class confidence thresholds.
    # Bikes/motos score ~0.21 avg in dense traffic — far below the 0.45 car threshold.
    # Run model at 0.20 minimum, then filter per-class.
    class_conf_thresholds = {
        1: 0.25,   # bicycle
        3: 0.25,   # motorcycle  
        2: settings.CONFIDENCE_THRESHOLD,   # car
        5: settings.CONFIDENCE_THRESHOLD,   # bus
        7: settings.CONFIDENCE_THRESHOLD,   # truck
    }
    model_min_conf = min(class_conf_thresholds.values())

    # Counters
    crossing_counts: dict = {}   # str(path_id) -> {"A_TO_B": int, "B_TO_A": int}
    track_history: dict = {}     # track_id -> last (cx, cy)
    track_class_map: dict = {}
    unique_ids: set = set()
    # Sequential display IDs: maps raw ByteTrack ID -> 1-indexed label
    display_id_seq: int = 0
    display_id_map: dict = {}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Resize to TARGET_IMGSZ (default 640) — never upscale
    target_imgsz = settings.TARGET_IMGSZ
    scale = min(target_imgsz / orig_w, target_imgsz / orig_h, 1.0)
    vid_w = int(orig_w * scale) & ~1
    vid_h = int(orig_h * scale) & ~1
    stream_needs_resize = (vid_w != orig_w or vid_h != orig_h)
    print(f"[Stream] Frame size: {orig_w}x{orig_h} -> {vid_w}x{vid_h}")

    # Scale normalized gate coordinates (0.0-1.0) -> actual frame pixel positions
    for p in paths:
        p["coordinates"] = [
            {"x": float(pt["x"]) * vid_w, "y": float(pt["y"]) * vid_h}
            for pt in p["coordinates"]
        ]

    stride = 2  # process every 2nd frame for speed
    frame_no = 0
    processed_no = 0
    stream_start = time.time()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                # loop video for continuous stream
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_no = 0
                continue

            # Resize to processing resolution (640p) before any other op
            if stream_needs_resize:
                frame = cv2.resize(frame, (vid_w, vid_h), interpolation=cv2.INTER_LINEAR)

            frame_no += 1
            if frame_no % stride != 0:
                continue

            processed_no += 1
            elapsed = time.time() - stream_start
            current_fps = processed_no / max(elapsed, 0.001)

            # ── Preprocess ───────────────────────────────────────────────────
            enhanced, _ = preprocess_frame(frame, brightness_threshold=70.0)

            # ── YOLOv8 Inference ─────────────────────────────────────────────
            try:
                # Run at model_min_conf so bikes are NOT pre-filtered by YOLO NMS.
                # Per-class thresholds are applied in the loop below.
                results = model.predict(
                    enhanced,
                    device=device,
                    verbose=False,
                    half=(device == "cuda"),
                    classes=vehicle_class_ids,
                    conf=model_min_conf,
                )
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    results = model.predict(
                        enhanced,
                        device="cpu",
                        verbose=False,
                        half=False,
                        classes=vehicle_class_ids,
                        conf=model_min_conf,
                    )
                else:
                    break

            result = results[0]
            det_xyxy, det_conf, det_class = [], [], []

            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                # Always prefer result.names; fall back to hardcoded map
                if result.names and cls_id in result.names:
                    class_name = result.names[cls_id]
                else:
                    class_name = default_classes.get(cls_id)
                # Normalize 'motorbike' alias used by some model weights
                if class_name == "motorbike":
                    class_name = "motorcycle"
                # Apply per-class confidence threshold (NOT the global threshold first—
                # bikes/motos use 0.25 and would be dropped by the global 0.45 check).
                required_conf = class_conf_thresholds.get(cls_id, settings.CONFIDENCE_THRESHOLD)
                if conf < required_conf:
                    continue
                if class_name not in vehicle_names:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                det_xyxy.append([x1, y1, x2, y2])
                det_conf.append(conf)
                det_class.append(cls_id)

            annotated = frame.copy()

            # ── Draw gate polylines ───────────────────────────────────────────
            for p in paths:
                coords = p["coordinates"]
                if len(coords) >= 2:
                    pts = np.array([[int(c["x"]), int(c["y"])] for c in coords], dtype=np.int32)
                    cv2.polylines(annotated, [pts], isClosed=False, color=(255, 80, 220), thickness=3)
                    cv2.putText(annotated, p["label"], (int(coords[0]["x"]), int(coords[0]["y"]) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 80, 220), 2, cv2.LINE_AA)

            active_count = 0

            if len(det_xyxy) > 0:
                detections = sv.Detections(
                    xyxy=np.array(det_xyxy, dtype=np.float32),
                    confidence=np.array(det_conf, dtype=np.float32),
                    class_id=np.array(det_class, dtype=np.int32),
                )
                tracked = tracker.update(detections)
                active_count = len(tracked)

                labels = []
                for idx in range(len(tracked)):
                    t_id = int(tracked.tracker_id[idx])
                    cls_id = int(tracked.class_id[idx])
                    conf = float(tracked.confidence[idx])
                    class_name = track_class_map.get(t_id, default_classes.get(cls_id, "vehicle"))
                    if result.names and cls_id in result.names:
                        class_name = result.names[cls_id]
                    track_class_map[t_id] = class_name
                    unique_ids.add(t_id)
                    # Assign sequential display ID so labels show #1, #2 … not large ByteTrack counters
                    if t_id not in display_id_map:
                        display_id_seq += 1
                        display_id_map[t_id] = display_id_seq
                    disp_id = display_id_map[t_id]
                    labels.append(f"#{disp_id} {class_name} {conf:.2f}")

                    x1, y1, x2, y2 = tracked.xyxy[idx]
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                    # ── Line crossing detection ───────────────────────────────
                    if t_id in track_history:
                        prev_pt = track_history[t_id]
                        for p in paths:
                            direction = crossing_detector.detect_crossing(
                                track_id=t_id,
                                prev_pt=prev_pt,
                                curr_pt=(cx, cy),
                                path_id=p["id"],
                                polyline_pts=p["coordinates"],
                                frame_no=frame_no,
                            )
                            if direction:
                                pid_str = str(p["id"])
                                if pid_str not in crossing_counts:
                                    crossing_counts[pid_str] = {"A_TO_B": 0, "B_TO_A": 0}
                                crossing_counts[pid_str][direction] += 1

                    track_history[t_id] = (cx, cy)

                # Draw bounding boxes + labels in one call (sv 0.14 API)
                annotated = box_annotator.annotate(scene=annotated, detections=tracked, labels=labels)

            # ── Draw HUD ─────────────────────────────────────────────────────
            annotated = _draw_hud_overlay(
                frame=annotated,
                active_count=active_count,
                unique_count=len(unique_ids),
                crossing_counts=crossing_counts,
                paths=paths,
                fps=current_fps,
                frame_no=frame_no,
            )

            # ── Encode JPEG and yield ─────────────────────────────────────────
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buf.tobytes()
                + b"\r\n"
            )

    finally:
        cap.release()
        torch.cuda.empty_cache()
        gc.collect()


@router.post("/upload-video", response_model=VideoUploadResponse)
async def upload_video(file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    """
    1. Upload video file to server.
    2. Extract first frame as JPEG for React Konva canvas drawer.
    3. Register metadata in PostgreSQL database.
    """
    video_id = uuid.uuid4()
    extension = os.path.splitext(file.filename)[1]
    filename = f"{video_id}{extension}"
    filepath = os.path.join(settings.UPLOAD_DIR, filename)
    
    # Save video locally
    with open(filepath, "wb") as buffer:
        buffer.write(await file.read())
        
    # Extract first frame
    cap = cv2.VideoCapture(filepath)
    success, frame = cap.read()
    frame_filename = f"{video_id}.jpg"
    frame_path = os.path.join(settings.FIRST_FRAME_DIR, frame_filename)
    
    if success:
        cv2.imwrite(frame_path, frame)
    else:
        # Create a dummy blank frame if OpenCV fails
        import numpy as np
        blank_frame = np.zeros((480, 640, 3), np.uint8)
        cv2.imwrite(frame_path, blank_frame)
    cap.release()
    
    # Insert entry into Postgres
    query = text("""
        INSERT INTO videos (id, filename, filepath, status) 
        VALUES (:id, :filename, :filepath, 'pending')
    """)
    await db.execute(query, {
        "id": video_id,
        "filename": file.filename,
        "filepath": filepath
    })
    await db.commit()
    
    return VideoUploadResponse(
        video_id=video_id,
        status="pending",
        filename=file.filename
    )


@router.get("/get-frame/{video_id}")
async def get_video_first_frame(video_id: UUID):
    """Retrieve the extracted first-frame JPEG for canvas rendering."""
    frame_path = os.path.join(settings.FIRST_FRAME_DIR, f"{video_id}.jpg")
    if not os.path.exists(frame_path):
        raise HTTPException(status_code=404, detail="Frame not found for the requested video ID.")
    return FileResponse(frame_path, media_type="image/jpeg")


@router.get("/get-processed-video/{video_id}")
async def get_processed_video(video_id: UUID):
    """Retrieve the visually annotated processed MP4 video file with bounding boxes & HUD counts."""
    video_path = os.path.join("storage", "processed_videos", f"{video_id}.mp4")
    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Processed video not found or still processing.")
    return FileResponse(video_path, media_type="video/mp4")


@router.get("/videos")
async def list_videos(db: AsyncSession = Depends(get_db)):
    """List all uploaded videos with status and metadata, newest first.
    Used by the frontend Video History panel.
    """
    query = text("""
        SELECT id, filename, status, frame_count, fps, duration_sec, processed_at
        FROM videos
        ORDER BY processed_at DESC NULLS LAST, id DESC
        LIMIT 100
    """)
    rows = (await db.execute(query)).fetchall()

    videos = []
    for r in rows:
        videos.append({
            "id":           str(r[0]),
            "filename":     r[1],
            "status":       r[2],
            "frame_count":  r[3],
            "fps":          float(r[4]) if r[4] else None,
            "duration_sec": float(r[5]) if r[5] else None,
            "processed_at": r[6].isoformat() if r[6] else None,
        })

    return {"videos": videos}


@router.get("/stream-detection/{video_id}")
async def stream_detection(video_id: UUID, db: AsyncSession = Depends(get_db)):
    """
    Real-time MJPEG object detection stream.
    Streams YOLOv8 + ByteTrack annotated frames with bounding boxes,
    labels, and gate crossing counts HUD as multipart/x-mixed-replace.
    """
    # Verify video exists in DB
    row = (await db.execute(
        text("SELECT id FROM videos WHERE id = :id"), {"id": video_id}
    )).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Video not found.")

    return StreamingResponse(
        _stream_detection_frames(str(video_id)),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


@router.post("/process-video/{video_id}")
async def process_video(video_id: UUID, stride: int = Query(default=None, ge=1, le=6, description="Process every Nth frame (1=every frame, 2=every other, etc.)"), db: AsyncSession = Depends(get_db)):
    """Triggers background processing.  Tries Celery first; falls back to a
    background thread if Redis / the Celery broker is unavailable."""
    # Check if video exists
    v_query = text("SELECT id, filepath, status FROM videos WHERE id = :id")
    video = (await db.execute(v_query, {"id": video_id})).fetchone()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found.")

    # Resolve stride: use query param if provided, else fall back to config
    effective_stride = stride if stride is not None else settings.FRAME_STRIDE

    # Update status to processing in database
    u_query = text("UPDATE videos SET status = 'processing' WHERE id = :id")
    await db.execute(u_query, {"id": video_id})
    await db.commit()

    # ── Try Celery first ────────────────────────────────────────────────────
    try:
        from celery_worker import process_video_task
        task = process_video_task.delay(str(video_id), effective_stride)
        return {"task_id": task.id, "status": "queued", "mode": "celery"}
    except Exception as celery_err:
        print(f"[process-video] Celery unavailable ({celery_err}), falling back to thread worker.")

    # ── Fallback: run pipeline in a background thread ───────────────────────
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    def _run_pipeline_sync(vid_id: str, vid_path: str, vid_stride: int):
        """Runs the TrafficPipeline synchronously inside a worker thread."""
        from app.ai.pipeline import TrafficPipeline
        sync_engine_local = create_engine(settings.SYNC_DATABASE_URL, pool_pre_ping=True)
        SyncSession = sessionmaker(autocommit=False, autoflush=False, bind=sync_engine_local)
        db_sync = SyncSession()
        try:
            # Mark as processing in Redis if available
            try:
                redis_client.hset(f"video:status:{vid_id}", mapping={
                    "status": "processing", "progress_pct": 0.0,
                    "current_frame": 0, "total_frames": 0
                })
            except Exception:
                pass

            pipeline = TrafficPipeline(video_id=vid_id, db_session=db_sync)
            result = pipeline.process(vid_path, stride=vid_stride)
            print(f"[ThreadWorker] Completed pipeline for video {vid_id}: {result}")

            try:
                redis_client.hset(f"video:status:{vid_id}", mapping={
                    "status": "done", "progress_pct": 100.0,
                })
            except Exception:
                pass
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[ThreadWorker] Pipeline failed for {vid_id}: {e}")
            try:
                db_sync.rollback()
                db_sync.execute(text("UPDATE videos SET status = 'failed' WHERE id = :id"), {"id": vid_id})
                db_sync.commit()
            except Exception:
                pass
        finally:
            db_sync.close()
            torch.cuda.empty_cache()
            gc.collect()

    _executor = ThreadPoolExecutor(max_workers=2)
    loop = asyncio.get_event_loop()
    loop.run_in_executor(_executor, _run_pipeline_sync, str(video_id), video[1], effective_stride)

    return {"task_id": str(video_id), "status": "queued", "mode": "thread"}


@router.get("/video-status/{video_id}", response_model=VideoStatusResponse)
async def get_video_status(video_id: UUID, db: AsyncSession = Depends(get_db)):
    """Get frame-processing status from Redis cache or Postgres database fallback.
    Gracefully falls back to Postgres when Redis is unavailable.
    """
    redis_key = f"video:status:{video_id}"

    # ── Try Redis first (fast path) ──────────────────────────────────────────
    try:
        cache_data = redis_client.hgetall(redis_key)
        if cache_data:
            return VideoStatusResponse(
                status=cache_data.get(b"status", b"pending").decode(),
                progress_pct=float(cache_data.get(b"progress_pct", b"0.0").decode()),
                current_frame=int(cache_data.get(b"current_frame", b"0").decode()),
                total_frames=int(cache_data.get(b"total_frames", b"0").decode())
            )
    except Exception:
        pass  # Redis unavailable — fall through to Postgres

    # ── Postgres fallback ─────────────────────────────────────────────────────
    query = text("SELECT status, frame_count FROM videos WHERE id = :id")
    row = (await db.execute(query, {"id": video_id})).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Video not found.")

    status = row[0]
    total_frames = row[1] if row[1] else 0
    progress = 100.0 if status == "done" else 0.0

    return VideoStatusResponse(
        status=status,
        progress_pct=progress,
        current_frame=total_frames if status == "done" else 0,
        total_frames=total_frames
    )


@router.post("/save-drawn-paths", response_model=SavePathsResponse)
async def save_drawn_paths(payload: SavePathsRequest, db: AsyncSession = Depends(get_db)):
    """Saves user-drawn polylines (gates) overlaid on Konva stage canvas."""
    # Delete existing paths for video
    d_query = text("DELETE FROM drawn_paths WHERE video_id = :video_id")
    await db.execute(d_query, {"video_id": payload.video_id})
    
    saved_ids = []
    import json
    for path in payload.paths:
        path_id = uuid.uuid4()
        # Parse points into JSON serializable format
        coords_json = json.dumps([{"x": pt.x, "y": pt.y} for pt in path.coordinates])
        
        i_query = text("""
            INSERT INTO drawn_paths (id, video_id, label, coordinates, direction_a_label, direction_b_label)
            VALUES (:id, :video_id, :label, CAST(:coords AS jsonb), :dir_a, :dir_b)
        """)
        await db.execute(i_query, {
            "id": path_id,
            "video_id": payload.video_id,
            "label": path.label,
            "coords": coords_json,
            "dir_a": path.dir_a,
            "dir_b": path.dir_b
        })
        saved_ids.append(SavedPathResponse(id=path_id, label=path.label))
        
    await db.commit()
    return SavePathsResponse(saved_paths=saved_ids)


@router.get("/get-tracking-data/{video_id}", response_model=TrackingDataResponse)
async def get_tracking_data(
    video_id: UUID,
    frame_start: int = Query(0, ge=0),
    frame_end: int = Query(500, ge=1),
    db: AsyncSession = Depends(get_db)
):
    """Retrieves paginated spatiotemporal vehicle trajectories for map/video sync replays."""
    # Fetch vehicles first seen within range or active
    v_query = text("""
        SELECT id, track_id, class_name, confidence_avg 
        FROM vehicles 
        WHERE video_id = :video_id AND first_seen_frame <= :frame_end AND (last_seen_frame >= :frame_start OR last_seen_frame IS NULL)
    """)
    v_rows = (await db.execute(v_query, {"video_id": video_id, "frame_start": frame_start, "frame_end": frame_end})).fetchall()
    
    vehicles_data = []
    for vr in v_rows:
        v_uuid, track_id, class_name, conf = vr
        
        # Fetch trajectory points inside window
        t_query = text("""
            SELECT frame_no, cx, cy, timestamp_ms 
            FROM trajectories 
            WHERE vehicle_id = :v_uuid AND frame_no >= :frame_start AND frame_no <= :frame_end
            ORDER BY frame_no ASC
        """)
        t_rows = (await db.execute(t_query, {"v_uuid": v_uuid, "frame_start": frame_start, "frame_end": frame_end})).fetchall()
        
        trajectory = [
            TrajectoryPoint(frame_no=tr[0], cx=tr[1], cy=tr[2], timestamp_ms=tr[3]) 
            for tr in t_rows
        ]
        
        vehicles_data.append(VehicleTrackData(
            track_id=track_id,
            class_name=class_name,
            confidence_avg=conf,
            trajectory=trajectory
        ))
        
    return TrackingDataResponse(
        video_id=video_id,
        frame_start=frame_start,
        frame_end=frame_end,
        total_records=len(vehicles_data),
        vehicles=vehicles_data
    )


@router.get("/get-path-stats/{video_id}", response_model=PathStatsResponse)
async def get_path_stats(video_id: UUID, db: AsyncSession = Depends(get_db)):
    """Get per-gate metrics grouped by vehicle type and direction.
    Redis is used as a fast-path live counter; Postgres is the authoritative fallback.
    All Redis calls are wrapped so the endpoint works even when Redis is unavailable.
    """
    # Load paths
    p_query = text("""
        SELECT id, label, direction_a_label, direction_b_label 
        FROM drawn_paths 
        WHERE video_id = :video_id
    """)
    paths = (await db.execute(p_query, {"video_id": video_id})).fetchall()

    results = []
    for p in paths:
        p_id, label, dir_a, dir_b = p

        # ── Try reading live counters from Redis first ─────────────────────────
        flow_a_to_b = 0
        flow_b_to_a = 0
        try:
            flow_a_to_b = int(redis_client.get(f"traffic:count:{video_id}:{p_id}:A_TO_B") or 0)
            flow_b_to_a = int(redis_client.get(f"traffic:count:{video_id}:{p_id}:B_TO_A") or 0)
        except Exception:
            pass  # Redis unavailable — will fall through to Postgres below

        # ── Postgres fallback when Redis has no data ────────────────────────────
        if flow_a_to_b == 0 and flow_b_to_a == 0:
            c_query = text("""
                SELECT direction, COUNT(*) 
                FROM path_crossings 
                WHERE path_id = :p_id 
                GROUP BY direction
            """)
            counts = (await db.execute(c_query, {"p_id": p_id})).fetchall()
            for row in counts:
                if row[0] == "A_TO_B":
                    flow_a_to_b = row[1]
                elif row[0] == "B_TO_A":
                    flow_b_to_a = row[1]

        # ── Grouped vehicle class breakdown from Postgres ──────────────────────
        class_query = text("""
            SELECT v.class_name, pc.direction, COUNT(pc.id)
            FROM path_crossings pc
            JOIN vehicles v ON pc.vehicle_id = v.id
            WHERE pc.path_id = :p_id
            GROUP BY v.class_name, pc.direction
            ORDER BY v.class_name
        """)
        class_rows = (await db.execute(class_query, {"p_id": p_id})).fetchall()

        # Aggregate rows into per-class dict with directional splits
        class_dict: dict = {}  # class_name -> {a_to_b, b_to_a}
        for cr in class_rows:
            cls_name, direction, cnt = cr[0], cr[1], cr[2]
            if cls_name not in class_dict:
                class_dict[cls_name] = {"a_to_b": 0, "b_to_a": 0}
            if direction == "A_TO_B":
                class_dict[cls_name]["a_to_b"] += cnt
            elif direction == "B_TO_A":
                class_dict[cls_name]["b_to_a"] += cnt

        class_breakdown = [
            ClassBreakdown(
                class_name=cls_name,
                count=vals["a_to_b"] + vals["b_to_a"],
                a_to_b_count=vals["a_to_b"],
                b_to_a_count=vals["b_to_a"],
            )
            for cls_name, vals in class_dict.items()
        ]

        # ── If Postgres has no rows, check Redis per-class counters ────────────
        if not class_breakdown:
            redis_class_dict: dict = {}
            try:
                # Key: traffic:count:{video_id}:{path_id}:{direction}:{class_name}
                for direction_key in ["A_TO_B", "B_TO_A"]:
                    pattern = f"traffic:count:{video_id}:{p_id}:{direction_key}:*"
                    keys = redis_client.keys(pattern)
                    for k in keys:
                        parts = k.decode().split(":")
                        if len(parts) >= 7:
                            c_name = parts[6]
                            cnt = int(redis_client.get(k) or 0)
                            if c_name not in redis_class_dict:
                                redis_class_dict[c_name] = {"a_to_b": 0, "b_to_a": 0}
                            if direction_key == "A_TO_B":
                                redis_class_dict[c_name]["a_to_b"] += cnt
                            else:
                                redis_class_dict[c_name]["b_to_a"] += cnt
            except Exception:
                pass  # Redis unavailable — class_breakdown stays empty, that's fine

            class_breakdown = [
                ClassBreakdown(
                    class_name=cn,
                    count=vals["a_to_b"] + vals["b_to_a"],
                    a_to_b_count=vals["a_to_b"],
                    b_to_a_count=vals["b_to_a"],
                )
                for cn, vals in redis_class_dict.items()
            ]

        results.append(PathStats(
            path_id=p_id,
            label=label,
            direction_a_label=dir_a,
            direction_b_label=dir_b,
            a_to_b_count=flow_a_to_b,
            b_to_a_count=flow_b_to_a,
            class_breakdown=class_breakdown
        ))

    return PathStatsResponse(video_id=video_id, paths=results)


@router.get("/get-analytics/{video_id}", response_model=AnalyticsResponse)
async def get_analytics(video_id: UUID, db: AsyncSession = Depends(get_db)):
    """Fetch complete Dashboard analytical aggregates."""
    # 1. Total unique vehicles detected
    total_query = text("SELECT COUNT(*) FROM vehicles WHERE video_id = :video_id")
    total_vehicles = (await db.execute(total_query, {"video_id": video_id})).scalar() or 0
    
    # 2. General class breakdowns
    cls_query = text("""
        SELECT class_name, COUNT(*) 
        FROM vehicles 
        WHERE video_id = :video_id 
        GROUP BY class_name
    """)
    cls_rows = (await db.execute(cls_query, {"video_id": video_id})).fetchall()
    class_breakdown = [ClassBreakdown(class_name=r[0], count=r[1]) for r in cls_rows]
    
    # 3. Path statistics
    p_query = text("SELECT drawn_paths.id, drawn_paths.label, videos.duration_sec FROM drawn_paths JOIN videos ON drawn_paths.video_id = videos.id WHERE drawn_paths.video_id = :video_id")
    paths = (await db.execute(p_query, {"video_id": video_id})).fetchall()
    
    congestion_scores = []
    busiest_paths = []
    
    for p in paths:
        p_id, label, duration = p
        duration = duration if duration else 60.0 # fallback
        
        # Calculate total crossings
        cross_query = text("SELECT COUNT(*) FROM path_crossings WHERE path_id = :p_id")
        crossings = (await db.execute(cross_query, {"p_id": p_id})).scalar() or 0
        
        # Busiest paths mapping
        busiest_paths.append(BusiestPath(path_id=p_id, label=label, total_count=crossings))
        
        # Congestion crossings per minute
        crossings_per_min = float(crossings / (max(1.0, duration) / 60.0))
        
        # Score level color card: green (under 10), amber (10-30), red (over 30)
        level = "green"
        if crossings_per_min >= 30.0:
            level = "red"
        elif crossings_per_min >= 10.0:
            level = "amber"
            
        congestion_scores.append(IntersectionCongestion(
            path_id=p_id,
            label=label,
            crossings_per_min=round(crossings_per_min, 2),
            level=level
        ))
        
    # Sort busiest paths
    busiest_paths.sort(key=lambda x: x.total_count, reverse=True)
    
    return AnalyticsResponse(
        video_id=video_id,
        total_vehicles=total_vehicles,
        class_breakdown=class_breakdown,
        congestion_scores=congestion_scores,
        top_busiest_paths=busiest_paths[:3]
    )


@router.get("/export-csv/{video_id}")
async def export_csv(video_id: UUID, db: AsyncSession = Depends(get_db)):
    """Generates downloadable CSV containing list of all gate crossing occurrences."""
    query = text("""
        SELECT pc.id, v.track_id, v.class_name, dp.label, pc.direction, pc.frame_no, pc.crossed_at
        FROM path_crossings pc
        JOIN vehicles v ON pc.vehicle_id = v.id
        JOIN drawn_paths dp ON pc.path_id = dp.id
        WHERE v.video_id = :video_id
        ORDER BY pc.frame_no ASC
    """)
    rows = (await db.execute(query, {"video_id": video_id})).fetchall()
    
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Headers
    writer.writerow([
        "Event ID", 
        "Vehicle Track ID", 
        "Vehicle Class", 
        "Gate Path Label", 
        "Crossing Direction", 
        "Frame Number", 
        "Timestamp"
    ])
    
    for r in rows:
        writer.writerow([
            str(r[0]),
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            r[6].strftime("%Y-%m-%d %H:%M:%S") if isinstance(r[6], datetime) else r[6]
        ])
        
    output.seek(0)
    
    headers = {
        "Content-Disposition": f"attachment; filename=traffic_crossings_{video_id}.csv"
    }
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv", headers=headers)
