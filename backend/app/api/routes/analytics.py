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
redis_client = redis.from_url(settings.REDIS_URL, protocol=2)

# Synchronous engine used by the streaming detection endpoint (runs outside async context)
_sync_engine = create_engine(settings.SYNC_DATABASE_URL, pool_pre_ping=True)
_SyncSession = sessionmaker(autocommit=False, autoflush=False, bind=_sync_engine)

IN_MEMORY_PROGRESS: dict = {}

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



def _stream_detection_frames(video_id: str, excluded_classes: str = None) -> Generator[bytes, None, None]:
    """
    Generator that runs YOLOv8 + ByteTrack on each video frame and yields
    annotated JPEG bytes in multipart/x-mixed-replace format.
    Supports real-time class exclusion, polygon zones, and custom settings.
    """
    from ultralytics import YOLO
    import supervision as sv
    from app.ai.tracker import TrafficTracker
    from app.ai.line_cross import LineCrossingDetector
    from app.ai.preprocess import preprocess_frame

    db = _SyncSession()

    # Parse excluded classes
    excluded_set = set()
    if excluded_classes:
        mapping = {
            "cars": "car", "trucks": "truck", "taxis": "taxi",
            "motorbikes": "motorcycle", "bicycles": "bicycle",
            "pedestrians": "pedestrian"
        }
        for c in excluded_classes.lower().split(","):
            c_stripped = c.strip()
            excluded_set.add(mapping.get(c_stripped, c_stripped))

    try:
        # ── Fetch video metadata and dynamic configurations ───────────────────
        row = db.execute(
            text("SELECT filepath, is_live, model_size, confidence_threshold, frame_skip, model_choice, use_sahi, sahi_slice_size, sahi_overlap_ratio, sahi_target_classes, sahi_frame_interval "
                 "FROM videos WHERE id = :id"),
            {"id": video_id}
        ).fetchone()
        if not row:
            return

        video_path = row[0]
        is_live = bool(row[1]) if row[1] is not None else False
        model_size = int(row[2]) if row[2] else 640
        confidence_threshold = float(row[3]) if row[3] else settings.CONFIDENCE_THRESHOLD
        frame_skip = bool(row[4]) if row[4] is not None else True
        model_choice = row[5] if len(row) > 5 and row[5] else settings.YOLO_MODEL
        use_sahi = bool(row[6]) if len(row) > 6 and row[6] is not None else False
        sahi_slice_size = int(row[7]) if len(row) > 7 and row[7] is not None else 640
        sahi_overlap_ratio = float(row[8]) if len(row) > 8 and row[8] is not None else 0.2
        sahi_target_classes_raw = row[9] if len(row) > 9 and row[9] else "motorcycle,bicycle,pedestrian"
        sahi_target_classes = [c.strip() for c in sahi_target_classes_raw.split(",") if c.strip()]
        sahi_frame_interval = int(row[10]) if len(row) > 10 and row[10] is not None else 2

        # Check if file exists (unless it's an RTSP / Live Stream URL)
        if not is_live and not os.path.exists(video_path):
            return

        # ── Load drawn paths (gates and polygon zones) ────────────────────────
        path_rows = db.execute(
            text("SELECT id, label, coordinates, direction_a_label, direction_b_label, is_polygon "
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
                "is_polygon": bool(pr[5]) if len(pr) > 5 and pr[5] is not None else False
            })

    finally:
        db.close()

    # ── AI model & tracker init ───────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from app.ai.pipeline import SUPPORTED_MODELS
    weight_file = SUPPORTED_MODELS.get(model_choice, settings.YOLO_MODEL)
    model = YOLO(weight_file)
    tracker = TrafficTracker()
    crossing_detector = LineCrossingDetector(debounce_frames=30)
    box_annotator = sv.BoxAnnotator(thickness=1, text_scale=0.32, text_thickness=1, text_padding=2)

    # 0=person (pedestrian), 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
    vehicle_class_ids = [0, 1, 2, 3, 5, 7]
    default_classes = {0: "pedestrian", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    vehicle_names = {"car", "motorcycle", "bus", "truck", "bicycle", "rickshaw", "auto", "tractor", "vehicle", "pedestrian", "taxi"}

    # Per-class confidence thresholds
    class_conf_thresholds = {
        0: 0.35,   # pedestrian
        1: 0.25,   # bicycle
        3: 0.25,   # motorcycle  
        2: confidence_threshold,   # car
        5: confidence_threshold,   # bus
        7: confidence_threshold,   # truck
    }
    model_min_conf = min(class_conf_thresholds.values())

    # Counters
    crossing_counts: dict = {}   # str(path_id) -> {"A_TO_B": int, "B_TO_A": int}
    track_history: dict = {}     # track_id -> last (cx, cy)
    track_class_map: dict = {}
    unique_ids: set = set()
    display_id_seq: int = 0
    display_id_map: dict = {}
    
    # Spatial polygon occupancy
    vehicle_zone_occupancy: dict = {} # track_id -> set of active polygons

    def point_in_polygon(cx: float, cy: float, polygon_coords: list) -> bool:
        n = len(polygon_coords)
        inside = False
        if n < 3:
            return False
        p1x, p1y = polygon_coords[0]['x'], polygon_coords[0]['y']
        for i in range(n + 1):
            p2x, p2y = polygon_coords[i % n]['x'], polygon_coords[i % n]['y']
            if cy > min(p1y, p2y):
                if cy <= max(p1y, p2y):
                    if cx <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (cy - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or cx <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        return inside

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Resize to model_size (never upscale)
    scale = min(model_size / max(1, orig_w), model_size / max(1, orig_h), 1.0)
    vid_w = int(orig_w * scale) & ~1
    vid_h = int(orig_h * scale) & ~1
    stream_needs_resize = (vid_w != orig_w or vid_h != orig_h)
    print(f"[Stream] Processing size: {orig_w}x{orig_h} -> {vid_w}x{vid_h} (scale={scale:.3f})")

    # Scale normalized coordinates (0.0-1.0) -> actual frame pixel positions
    for p in paths:
        p["coordinates"] = [
            {"x": float(pt["x"]) * vid_w, "y": float(pt["y"]) * vid_h}
            for pt in p["coordinates"]
        ]

    stride = 2 if frame_skip else 1  # process stride
    frame_no = 0
    processed_no = 0
    stream_start = time.time()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                if is_live:
                    # RTSP stream disconnected temporarily, wait and retry
                    time.sleep(0.5)
                    continue
                else:
                    # Video stream finished — stop yielding frames
                    break

            # Resize to processing resolution
            if stream_needs_resize:
                frame = cv2.resize(frame, (vid_w, vid_h), interpolation=cv2.INTER_LINEAR)

            frame_no += 1
            if frame_no % stride != 0:
                continue

            processed_no += 1
            elapsed = time.time() - stream_start
            current_fps = processed_no / max(elapsed, 0.001)

            # Check SAHI keyframe skipping
            is_sahi_keyframe = False
            if use_sahi:
                if sahi_frame_interval <= 1 or (frame_no % sahi_frame_interval == 1):
                    is_sahi_keyframe = True

            # ── Preprocess ───────────────────────────────────────────────────
            enhanced, _ = preprocess_frame(frame, brightness_threshold=70.0)

            # ── Inference (SAHI vs Standard) ─────────────────────────────────
            if use_sahi and is_sahi_keyframe:
                from app.ai.slicing import SlicedInferenceEngine
                results_obj, tiles_count, extra_detections, overhead_ms = SlicedInferenceEngine.predict(
                    frame=enhanced,
                    model=model,
                    device=device,
                    half=(device == "cuda"),
                    classes=vehicle_class_ids,
                    conf_threshold=model_min_conf,
                    sahi_slice_size=sahi_slice_size,
                    sahi_overlap_ratio=sahi_overlap_ratio,
                    sahi_target_classes=sahi_target_classes
                )
                results = [results_obj]
            else:
                try:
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
                
                if result.names and cls_id in result.names:
                    class_name = result.names[cls_id]
                else:
                    class_name = default_classes.get(cls_id)
                    
                if class_name == "motorbike":
                    class_name = "motorcycle"
                elif class_name == "person":
                    class_name = "pedestrian"

                # Apply dynamic confidence
                required_conf = class_conf_thresholds.get(cls_id, confidence_threshold)
                if conf < required_conf:
                    continue

                # Apply HSV taxi detection heuristic
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                if class_name == "car":
                    h_f, w_f = frame.shape[:2]
                    ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(w_f, int(x2)), min(h_f, int(y2))
                    crop = frame[iy1:iy2, ix1:ix2]
                    if crop.size > 0:
                        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                        lower_yellow = np.array([12, 60, 60])
                        upper_yellow = np.array([35, 255, 255])
                        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
                        yellow_pct = (np.sum(mask > 0) / mask.size) * 100.0
                        if yellow_pct > 12.0:
                            class_name = "taxi"

                if class_name not in vehicle_names:
                    continue

                # Dynamic Class Filtering: Skip excluded classes from the overlay
                if class_name in excluded_set:
                    continue

                det_xyxy.append([x1, y1, x2, y2])
                det_conf.append(conf)
                det_class.append(cls_id)

            annotated = frame.copy()

            # ── Draw gate polylines and closed transparent polygon zones ────
            for p in paths:
                coords = p["coordinates"]
                if len(coords) >= 2:
                    pts = np.array([[int(c["x"]), int(c["y"])] for c in coords], dtype=np.int32)
                    is_poly = p.get("is_polygon", False)
                    if is_poly:
                        cv2.polylines(annotated, [pts], isClosed=True, color=(0, 229, 255), thickness=2)
                        overlay = annotated.copy()
                        cv2.fillPoly(overlay, [pts], color=(0, 229, 255))
                        cv2.addWeighted(overlay, 0.15, annotated, 0.85, 0, annotated)
                    else:
                        cv2.polylines(annotated, [pts], isClosed=False, color=(255, 80, 220), thickness=3)
                    
                    cv2.putText(annotated, p["label"], (int(coords[0]["x"]), int(coords[0]["y"]) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 229, 255) if is_poly else (255, 80, 220), 2, cv2.LINE_AA)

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
                    
                    # Resolve class name with taxi overrides
                    class_name = default_classes.get(cls_id, "vehicle")
                    if t_id in track_class_map:
                        class_name = track_class_map[t_id]
                    else:
                        # Fallback check
                        if result.names and cls_id in result.names:
                            class_name = result.names[cls_id]
                        if class_name == "person":
                            class_name = "pedestrian"
                        # Taxi heuristic check
                        x1, y1, x2, y2 = tracked.xyxy[idx]
                        if class_name == "car":
                            h_f, w_f = frame.shape[:2]
                            ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(w_f, int(x2)), min(h_f, int(y2))
                            crop = frame[iy1:iy2, ix1:ix2]
                            if crop.size > 0:
                                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                                lower_yellow = np.array([12, 60, 60])
                                upper_yellow = np.array([35, 255, 255])
                                mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
                                yellow_pct = (np.sum(mask > 0) / mask.size) * 100.0
                                if yellow_pct > 12.0:
                                    class_name = "taxi"
                        track_class_map[t_id] = class_name
                        
                    unique_ids.add(t_id)
                    
                    if t_id not in display_id_map:
                        display_id_seq += 1
                        display_id_map[t_id] = display_id_seq
                    disp_id = display_id_map[t_id]
                    labels.append(f"#{disp_id} {class_name} {conf:.2f}")

                    x1, y1, x2, y2 = tracked.xyxy[idx]
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                    # Publish to trajectory_events Redis stream for live streams
                    try:
                        lane_id = ""
                        for p in paths:
                            if p.get("is_polygon", False):
                                if point_in_polygon(cx, cy, p["coordinates"]):
                                    lane_id = str(p["id"])
                                    break
                        redis_client.xadd(
                            "trajectory_events",
                            {
                                "feed_id": str(video_id),
                                "vehicle_id": str(t_id),
                                "frame_id": str(frame_no),
                                "timestamp_ms": str(int((frame_no / 30.0) * 1000)),
                                "x": f"{cx:.3f}",
                                "y": f"{cy:.3f}",
                                "bbox_w": f"{float(x2 - x1):.3f}",
                                "bbox_h": f"{float(y2 - y1):.3f}",
                                "lane_id": lane_id,
                                "vehicle_class": str(class_name)
                            },
                            maxlen=5000,
                            approximate=True
                        )
                    except Exception as redis_err:
                        print(f"[Redis Live Stream Warning] Failed to publish trajectory event: {redis_err}")

                    # ── Spatial containment & Line crossings ──────────────────
                    for p in paths:
                        is_poly = p.get("is_polygon", False)
                        pid_str = str(p["id"])
                        
                        if is_poly:
                            inside = point_in_polygon(cx, cy, p["coordinates"])
                            active_set = vehicle_zone_occupancy.setdefault(t_id, set())
                            if inside:
                                if p["id"] not in active_set:
                                    active_set.add(p["id"])
                                    if pid_str not in crossing_counts:
                                        crossing_counts[pid_str] = {"A_TO_B": 0, "B_TO_A": 0}
                                    crossing_counts[pid_str]["A_TO_B"] += 1
                            else:
                                if p["id"] in active_set:
                                    active_set.remove(p["id"])
                                    if pid_str not in crossing_counts:
                                        crossing_counts[pid_str] = {"A_TO_B": 0, "B_TO_A": 0}
                                    crossing_counts[pid_str]["B_TO_A"] += 1
                        else:
                            if t_id in track_history:
                                prev_pt = track_history[t_id]
                                direction = crossing_detector.detect_crossing(
                                    track_id=t_id,
                                    prev_pt=prev_pt,
                                    curr_pt=(cx, cy),
                                    path_id=p["id"],
                                    polyline_pts=p["coordinates"],
                                    frame_no=frame_no,
                                )
                                if direction:
                                    if pid_str not in crossing_counts:
                                        crossing_counts[pid_str] = {"A_TO_B": 0, "B_TO_A": 0}
                                    crossing_counts[pid_str][direction] += 1

                    track_history[t_id] = (cx, cy)

                # Draw bounding boxes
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

            # Compress to JPEG
            ret_enc, buf = cv2.imencode('.jpg', annotated)
            if not ret_enc:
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


from pydantic import BaseModel

class StreamUploadRequest(BaseModel):
    label: str
    stream_url: str
    model_size: Optional[int] = 640
    confidence_threshold: Optional[float] = 0.45
    frame_skip: Optional[bool] = True
    model_choice: Optional[str] = "yolo11s"
    use_sahi: Optional[bool] = False
    sahi_slice_size: Optional[int] = 640
    sahi_overlap_ratio: Optional[float] = 0.2
    sahi_target_classes: Optional[str] = "motorcycle,bicycle,pedestrian"
    sahi_frame_interval: Optional[int] = 2

@router.post("/upload-stream")
async def upload_stream(payload: StreamUploadRequest, db: AsyncSession = Depends(get_db)):
    """
    Register a live CCTV RTSP stream in the system, extract the first frame
    as snapshot, and save metadata to DB.
    """
    video_id = uuid.uuid4()
    
    # Grab snapshot frame from RTSP feed to allow drawing zones
    print(f"[RTSP Ingest] Attempting connection to stream: {payload.stream_url}")
    cap = cv2.VideoCapture(payload.stream_url)
    success, frame = cap.read()
    frame_filename = f"{video_id}.jpg"
    frame_path = os.path.join(settings.FIRST_FRAME_DIR, frame_filename)
    
    if success:
        cv2.imwrite(frame_path, frame)
        print(f"[RTSP Ingest] Successfully captured first frame snapshot!")
    else:
        # Capture failed or timed out: create an elegant blank dark frame placeholder
        print(f"[RTSP Ingest Warning] Failed to connect. Creating elegant placeholder.")
        import numpy as np
        placeholder = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(placeholder, "CCTV Feed Standby", (150, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 229, 255), 2, cv2.LINE_AA)
        cv2.imwrite(frame_path, placeholder)
    cap.release()
    
    # Insert entry into DB
    query = text("""
        INSERT INTO videos (id, filename, filepath, status, is_live, model_size, confidence_threshold, frame_skip, model_choice, use_sahi, sahi_slice_size, sahi_overlap_ratio, sahi_target_classes, sahi_frame_interval) 
        VALUES (:id, :filename, :filepath, 'pending', TRUE, :model_size, :confidence_threshold, :frame_skip, :model_choice, :use_sahi, :sahi_slice_size, :sahi_overlap_ratio, :sahi_target_classes, :sahi_frame_interval)
    """)
    await db.execute(query, {
        "id": video_id,
        "filename": payload.label,
        "filepath": payload.stream_url,
        "model_size": payload.model_size,
        "confidence_threshold": payload.confidence_threshold,
        "frame_skip": payload.frame_skip,
        "model_choice": payload.model_choice,
        "use_sahi": payload.use_sahi,
        "sahi_slice_size": payload.sahi_slice_size,
        "sahi_overlap_ratio": payload.sahi_overlap_ratio,
        "sahi_target_classes": payload.sahi_target_classes,
        "sahi_frame_interval": payload.sahi_frame_interval
    })
    await db.commit()
    
    return {
        "video_id": str(video_id),
        "status": "pending",
        "filename": payload.label
    }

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
    INSERT INTO videos (
        id,
        filename,
        filepath,
        status,
        is_live,
        model_size,
        confidence_threshold,
        frame_skip,
        model_choice,
        use_sahi,
        sahi_slice_size,
        sahi_overlap_ratio,
        sahi_target_classes,
        sahi_frame_interval,
        sahi_tiles_processed,
        sahi_extra_detections,
        avg_sahi_overhead_ms
    ) 
    VALUES (
        :id,
        :filename,
        :filepath,
        'pending',
        :is_live,
        :model_size,
        :confidence_threshold,
        :frame_skip,
        :model_choice,
        FALSE,
        640,
        0.2,
        'motorcycle,bicycle,pedestrian',
        2,
        0,
        0,
        0.0
    )
""")

    await db.execute(query, {
        "id": video_id,
        "filename": file.filename,
        "filepath": filepath,
        "is_live": False,
        "model_size": 640,
        "confidence_threshold": 0.45,
        "frame_skip": True,
        "model_choice": "yolo11s",
        "use_sahi": False,
        "sahi_slice_size": 640,
        "sahi_overlap_ratio": 0.2,
        "sahi_target_classes": "motorcycle,bicycle,pedestrian",
        "sahi_frame_interval": 2,
        "sahi_tiles_processed": 0,
        "sahi_extra_detections": 0,
        "avg_sahi_overhead_ms": 0.0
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
        SELECT id, filename, status, frame_count, fps, duration_sec, processed_at, model_choice, use_sahi, sahi_tiles_processed, sahi_extra_detections, avg_sahi_overhead_ms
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
            "model_choice": r[7] if len(r) > 7 and r[7] else "yolo11s",
            "use_sahi":     bool(r[8]) if len(r) > 8 and r[8] is not None else False,
            "sahi_tiles_processed": r[9] if len(r) > 9 and r[9] is not None else 0,
            "sahi_extra_detections": r[10] if len(r) > 10 and r[10] is not None else 0,
            "avg_sahi_overhead_ms": float(r[11]) if len(r) > 11 and r[11] is not None else 0.0
        })

    return {"videos": videos}


@router.get("/stream-detection/{video_id}")
async def stream_detection(video_id: UUID, excluded_classes: Optional[str] = Query(None), db: AsyncSession = Depends(get_db)):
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
        _stream_detection_frames(str(video_id), excluded_classes=excluded_classes),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


@router.post("/process-video/{video_id}")
async def process_video(
    video_id: UUID,
    stride: Optional[int] = Query(default=None),
    model_size: Optional[int] = Query(default=None),
    confidence_threshold: Optional[float] = Query(default=None),
    frame_skip: Optional[bool] = Query(default=None),
    model_choice: Optional[str] = Query(default=None),
    use_sahi: Optional[bool] = Query(default=None),
    sahi_slice_size: Optional[int] = Query(default=None),
    sahi_overlap_ratio: Optional[float] = Query(default=None),
    sahi_target_classes: Optional[str] = Query(default=None),
    sahi_frame_interval: Optional[int] = Query(default=None),
    db: AsyncSession = Depends(get_db)
):
    """Triggers background processing. Tries Celery first; falls back to a
    background thread if Redis / the Celery broker is unavailable."""
    # Check if video exists
    v_query = text("SELECT id, filepath, status FROM videos WHERE id = :id")
    video = (await db.execute(v_query, {"id": video_id})).fetchone()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found.")

    # Update dynamic configurations if provided by the user
    update_fields = {}
    if model_size is not None:
        update_fields["model_size"] = model_size
    if confidence_threshold is not None:
        update_fields["confidence_threshold"] = confidence_threshold
    if frame_skip is not None:
        update_fields["frame_skip"] = frame_skip
    if model_choice is not None:
        update_fields["model_choice"] = model_choice
    if use_sahi is not None:
        update_fields["use_sahi"] = use_sahi
    if sahi_slice_size is not None:
        update_fields["sahi_slice_size"] = sahi_slice_size
    if sahi_overlap_ratio is not None:
        update_fields["sahi_overlap_ratio"] = sahi_overlap_ratio
    if sahi_target_classes is not None:
        update_fields["sahi_target_classes"] = sahi_target_classes
    if sahi_frame_interval is not None:
        update_fields["sahi_frame_interval"] = sahi_frame_interval
        
    if update_fields:
        set_clause = ", ".join(f"{k} = :{k}" for k in update_fields.keys())
        q = text(f"UPDATE videos SET {set_clause} WHERE id = :id")
        await db.execute(q, {**update_fields, "id": video_id})
        await db.commit()

    # Resolve stride: use query param if provided, else fall back to config
    effective_stride = stride if stride is not None else settings.FRAME_STRIDE

    # Update status to processing in database
    u_query = text("UPDATE videos SET status = 'processing' WHERE id = :id")
    await db.execute(u_query, {"id": video_id})
    await db.commit()

    # ── Try Celery only if an active worker is running ────────────────────────
    try:
        from celery_worker import celery_app, process_video_task
        inspector = celery_app.control.inspect(timeout=0.5)
        active_workers = inspector.ping() if inspector else None
        if active_workers:
            task = process_video_task.delay(str(video_id), effective_stride)
            return {"task_id": task.id, "status": "queued", "mode": "celery"}
        else:
            print("[process-video] No active Celery worker listening. Falling back to background thread worker.")
    except Exception as celery_err:
        print(f"[process-video] Celery ping failed ({celery_err}), falling back to background thread worker.")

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
            IN_MEMORY_PROGRESS[str(vid_id)] = {
                "status": "processing", "progress_pct": 0.0,
                "current_frame": 0, "total_frames": 0
            }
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

            tot_fr = result.get("total_frames", 0) if isinstance(result, dict) else 0
            IN_MEMORY_PROGRESS[str(vid_id)] = {
                "status": "done", "progress_pct": 100.0,
                "current_frame": tot_fr, "total_frames": tot_fr
            }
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
            IN_MEMORY_PROGRESS[str(vid_id)] = {
                "status": "failed", "progress_pct": 0.0,
                "current_frame": 0, "total_frames": 0
            }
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
    """Get frame-processing status from in-memory store, Redis cache, or Postgres database fallback."""
    vid_str = str(video_id)
    if vid_str in IN_MEMORY_PROGRESS:
        p = IN_MEMORY_PROGRESS[vid_str]
        return VideoStatusResponse(
            status=p.get("status", "processing"),
            progress_pct=float(p.get("progress_pct", 0.0)),
            current_frame=int(p.get("current_frame", 0)),
            total_frames=int(p.get("total_frames", 0))
        )

    redis_key = f"video:status:{video_id}"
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
        pass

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
            INSERT INTO drawn_paths (id, video_id, label, coordinates, direction_a_label, direction_b_label, is_polygon)
            VALUES (:id, :video_id, :label, CAST(:coords AS jsonb), :dir_a, :dir_b, :is_polygon)
        """)
        await db.execute(i_query, {
            "id": path_id,
            "video_id": payload.video_id,
            "label": path.label,
            "coords": coords_json,
            "dir_a": path.dir_a,
            "dir_b": path.dir_b,
            "is_polygon": bool(path.is_polygon)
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


@router.get("/export-excel/{video_id}")
async def export_excel(video_id: UUID, db: AsyncSession = Depends(get_db)):
    """
    Generates a beautifully aggregated multi-tab Excel spreadsheet containing
    15-minute intervals of traffic volume per class for each gate.
    """
    # Verify video exists
    v_query = text("SELECT id FROM videos WHERE id = :id")
    video = (await db.execute(v_query, {"id": video_id})).fetchone()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found.")

    # We run the Report Generator synchronously to construct sheet rows
    from app.ai.report_generator import TrafficReportGenerator
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy import create_engine
    
    sync_engine_local = create_engine(settings.SYNC_DATABASE_URL, pool_pre_ping=True)
    SyncSession = sessionmaker(autocommit=False, autoflush=False, bind=sync_engine_local)
    db_sync = SyncSession()
    
    try:
        generator = TrafficReportGenerator(db_sync)
        excel_bytes = generator.generate_excel_report(video_id)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to generate Excel report: {str(e)}")
    finally:
        db_sync.close()
        
    headers = {
        "Content-Disposition": f"attachment; filename=traffic_analytics_{video_id}.xlsx",
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0"
    }
    return StreamingResponse(
        io.BytesIO(excel_bytes),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers=headers
    )


# ---------------------------------------------------------------------------
# Production-Grade AI Enhancements (Master Prompt Alignment APIs)
# ---------------------------------------------------------------------------

@router.post("/optimize-model/{video_id}")
async def optimize_model(video_id: UUID, db: AsyncSession = Depends(get_db)):
    """
    Apply structured weight pruning, mixed-precision FP16 quantization, and export
    the YOLO model to ONNX, TorchScript, and TensorRT formats for hardware acceleration.
    """
    row = (await db.execute(
        text("SELECT filepath FROM videos WHERE id = :id"), {"id": video_id}
    )).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Video not found.")

    from app.ai.optimization import TrafficModelOptimizer
    try:
        # Resolve target model (yolov8m.pt or yolov8s.pt)
        model_name = settings.YOLO_MODEL
        optimizer = TrafficModelOptimizer(model_name)
        
        # Apply pruning & mixed precision quantization
        pruned_path = optimizer.apply_weight_pruning(amount=0.2)
        quantized_path = optimizer.apply_quantization_fp16()
        
        # Export ONNX & TorchScript
        onnx_path = optimizer.export_to_onnx(imgsz=640)
        torchscript_path = optimizer.export_to_torchscript(imgsz=640)
        
        return {
            "status": "success",
            "message": "Pruning, dynamic quantization, and ONNX/TorchScript compilation complete.",
            "components": {
                "base_model": model_name,
                "pruned_weights": pruned_path,
                "quantized_fp16_weights": quantized_path,
                "onnx_model": onnx_path,
                "torchscript_model": torchscript_path
            }
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Model optimization pipeline failed: {str(e)}")


@router.get("/explainability/{video_id}")
async def get_explainability_overlay(video_id: UUID, db: AsyncSession = Depends(get_db)):
    """
    Generates a real-time transparent Grad-CAM styled visual saliency attention heatmap
    overlay showing exactly which regions the model focused on during detection (XAI).
    """
    row = (await db.execute(
        text("SELECT filepath, is_live FROM videos WHERE id = :id"), {"id": video_id}
    )).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Video not found.")

    video_path = row[0]
    is_live = bool(row[1])

    # Grab target frame
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        # Elegant standby placeholder
        frame = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(frame, "CCTV Stream Saliency Standby", (100, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 229, 255), 2)

    from app.ai.explainability import TrafficXAIExplainability
    try:
        xai_engine = TrafficXAIExplainability(settings.YOLO_MODEL)
        xai_frame = xai_engine.generate_saliency_heatmap(frame)
        
        # Compress to JPEG
        _, buffer = cv2.imencode('.jpg', xai_frame)
        return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/jpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Saliency generation failed: {str(e)}")


class RetrainRequest(BaseModel):
    dataset_yaml: str
    epochs: Optional[int] = 5
    batch_size: Optional[int] = 8
    learning_rate: Optional[float] = 0.01
    device: Optional[str] = "cpu"

@router.post("/retrain")
async def trigger_model_retraining(payload: RetrainRequest):
    """
    Triggers customized model transfer learning/fine-tuning pipelines
    with parameters like learning rate, epochs, and targeted dataset path.
    """
    from app.ai.retraining import TrafficModelRetrainingPipeline
    try:
        pipeline = TrafficModelRetrainingPipeline(settings.YOLO_MODEL)
        results = pipeline.trigger_retraining(
            dataset_yaml_path=payload.dataset_yaml,
            epochs=payload.epochs,
            batch_size=payload.batch_size,
            lr0=payload.learning_rate,
            device=payload.device
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retraining invocation failed: {str(e)}")


@router.get("/run-testing-suite/{video_id}")
async def run_testing_suite(video_id: UUID):
    """
    Executes a complete 3-layer AI statistical validation, data validation,
    adversarial perturbation invariance checking, slice accuracy, bias check,
    and business KPI hardware footprint validation on target video crossings.
    """
    sync_engine_local = create_engine(settings.SYNC_DATABASE_URL, pool_pre_ping=True)
    SyncSession = sessionmaker(autocommit=False, autoflush=False, bind=sync_engine_local)
    db_sync = SyncSession()
    
    try:
        from app.ai.testing_suite import TrafficAITestingSuite
        tester = TrafficAITestingSuite(db_sync, video_id, settings.YOLO_MODEL)
        report = tester.run_all_tests()
        return report
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"AI Testing Suite runner encountered an error: {str(e)}")
    finally:
        db_sync.close()


# ---------------------------------------------------------------------------
# OmniTraffic v2 Intelligence Endpoints
# ---------------------------------------------------------------------------
from pydantic import BaseModel
from typing import Literal, List
from fastapi import WebSocket, WebSocketDisconnect

class SpeedRecord(BaseModel):
    vehicle_id: str
    speed_kmh: float
    confidence: float
    lane_id: Optional[str]

class SpeedResponse(BaseModel):
    feed_id: str
    as_of_ms: int
    vehicles: List[SpeedRecord]

@router.get("/v2/speed/{feed_id}", response_model=SpeedResponse)
async def get_v2_speed(
    feed_id: UUID, 
    lane_id: Optional[str] = Query(None), 
    min_confidence: Optional[float] = Query(0.0), 
    db: AsyncSession = Depends(get_db)
):
    """Retrieve latest speed estimates for all active vehicles on a feed."""
    query_str = """
        SELECT DISTINCT ON (vehicle_id) vehicle_id, speed_kmh, confidence, lane_id, timestamp_ms
        FROM vehicle_speed
        WHERE feed_id = :feed_id
    """
    params = {"feed_id": str(feed_id)}
    if lane_id:
        query_str += " AND lane_id = :lane_id"
        params["lane_id"] = lane_id
    if min_confidence > 0.0:
        query_str += " AND confidence >= :min_conf"
        params["min_conf"] = min_confidence
    query_str += " ORDER BY vehicle_id, created_at DESC"
    
    rows = (await db.execute(text(query_str), params)).fetchall()
    
    vehicles = []
    as_of_ms = int(time.time() * 1000)
    for r in rows:
        vehicles.append(SpeedRecord(
            vehicle_id=str(r[0]),
            speed_kmh=float(r[1]),
            confidence=float(r[2]),
            lane_id=r[3]
        ))
        if r[4] > 0:
            as_of_ms = int(r[4])
            
    return SpeedResponse(feed_id=str(feed_id), as_of_ms=as_of_ms, vehicles=vehicles)


class QueueLaneRecord(BaseModel):
    lane_id: str
    vehicle_count: int
    queue_length_m: float
    queue_growth_rate: float
    congestion_level: str

class QueueResponse(BaseModel):
    feed_id: str
    snapshot_ts: datetime
    lanes: List[QueueLaneRecord]

@router.get("/v2/queue/{feed_id}", response_model=QueueResponse)
async def get_v2_queue(feed_id: UUID, db: AsyncSession = Depends(get_db)):
    """Retrieve current queue state per lane for a specific feed."""
    query_str = """
        SELECT DISTINCT ON (lane_id) lane_id, vehicle_count, queue_length_m, queue_growth_rate, congestion_level, snapshot_ts
        FROM lane_queue_state
        WHERE feed_id = :feed_id
        ORDER BY lane_id, snapshot_ts DESC
    """
    rows = (await db.execute(text(query_str), {"feed_id": str(feed_id)})).fetchall()
    
    if not rows:
        raise HTTPException(status_code=404, detail="No queue snapshots generated yet.")
        
    lanes = []
    snapshot_ts = datetime.utcnow()
    for r in rows:
        lanes.append(QueueLaneRecord(
            lane_id=str(r[0]),
            vehicle_count=int(r[1]),
            queue_length_m=float(r[2]),
            queue_growth_rate=float(r[3]),
            congestion_level=r[4]
        ))
        snapshot_ts = r[5]
        
    return QueueResponse(feed_id=str(feed_id), snapshot_ts=snapshot_ts, lanes=lanes)


class ForecastHorizonRecord(BaseModel):
    horizon_minutes: int
    predicted_count: int
    congestion_level: str
    confidence: float
    lower_bound: int
    upper_bound: int

class ForecastResponse(BaseModel):
    feed_id: str
    lane_id: str
    generated_at: datetime
    forecast: List[ForecastHorizonRecord]

@router.get("/v2/forecast/{feed_id}", response_model=ForecastResponse)
async def get_v2_forecast(feed_id: UUID, lane_id: str, db: AsyncSession = Depends(get_db)):
    """Retrieve traffic forecast counts for next 5/15/60 minutes."""
    query_str = """
        SELECT horizon_minutes, predicted_count, congestion_level, confidence, generated_at
        FROM traffic_forecast
        WHERE feed_id = :feed_id AND lane_id = :lane_id
        ORDER BY generated_at DESC, horizon_minutes ASC
        LIMIT 3
    """
    rows = (await db.execute(text(query_str), {"feed_id": str(feed_id), "lane_id": lane_id})).fetchall()
    
    if not rows:
        raise HTTPException(status_code=422, detail="Insufficient history for forecasting on this lane.")
        
    forecasts = []
    generated_at = datetime.utcnow()
    for r in rows:
        predicted = int(r[1])
        # simple confidence bounds calculations
        lower_b = max(0, int(predicted * (1.0 - (1.0 - r[3]) * 0.5)))
        upper_b = int(predicted * (1.0 + (1.0 - r[3]) * 0.5))
        forecasts.append(ForecastHorizonRecord(
            horizon_minutes=int(r[0]),
            predicted_count=predicted,
            congestion_level=r[2],
            confidence=float(r[3]),
            lower_bound=lower_b,
            upper_bound=upper_b
        ))
        generated_at = r[4]
        
    return ForecastResponse(feed_id=str(feed_id), lane_id=lane_id, generated_at=generated_at, forecast=forecasts)


class HotspotPoint(BaseModel):
    x: float
    y: float
    intensity: float
    hotspot_type: str

class HeatmapResponse(BaseModel):
    feed_id: str
    lane_id: Optional[str]
    time_window_start: datetime
    time_window_end: datetime
    grid_shape: List[int]
    density_matrix: List[List[float]]
    hotspots: List[HotspotPoint]

@router.get("/v2/heatmap/{feed_id}", response_model=HeatmapResponse)
async def get_v2_heatmap(
    feed_id: str, 
    lane_id: Optional[str] = Query(None), 
    db: AsyncSession = Depends(get_db)
):
    """Retrieve latest spatial density matrix and hotspot coordinates."""
    now = datetime.utcnow()
    try:
        query_str = """
            SELECT time_window_start, time_window_end, grid_rows, grid_cols, density_matrix, hotspot_coords
            FROM trajectory_heatmap
            WHERE feed_id = :feed_id
        """
        params = {"feed_id": str(feed_id)}
        if lane_id:
            query_str += " AND lane_id = :lane_id"
            params["lane_id"] = lane_id
        query_str += " ORDER BY created_at DESC LIMIT 1"
        
        row = (await db.execute(text(query_str), params)).fetchone()
        
        if row:
            import json
            density = row[4]
            if isinstance(density, str):
                density = json.loads(density)
            hotspots_raw = row[5]
            if isinstance(hotspots_raw, str):
                hotspots_raw = json.loads(hotspots_raw)
                
            hotspots = [
                HotspotPoint(x=h["x"], y=h["y"], intensity=h["intensity"], hotspot_type=h["hotspot_type"])
                for h in hotspots_raw
            ]
            
            return HeatmapResponse(
                feed_id=str(feed_id),
                lane_id=lane_id,
                time_window_start=row[0],
                time_window_end=row[1],
                grid_shape=[int(row[2]), int(row[3])],
                density_matrix=density,
                hotspots=hotspots
            )
    except Exception:
        pass

    # ── Dynamic Spatial Trajectory Density Heatmap Calculation ─────────────────
    GRID_SIZE = 10
    try:
        traj_query = text("""
            SELECT t.cx, t.cy
            FROM trajectories t
            JOIN vehicles v ON t.vehicle_id = v.id
            WHERE v.video_id = :vid
        """)
        t_rows = (await db.execute(traj_query, {"vid": str(feed_id)})).fetchall()
    except Exception:
        t_rows = []

    grid_counts = [[0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    total_pts = len(t_rows)

    if total_pts > 0:
        all_x = [float(row[0]) for row in t_rows if row[0] is not None]
        all_y = [float(row[1]) for row in t_rows if row[1] is not None]
        max_x = max(all_x) if all_x else 1.0
        max_y = max(all_y) if all_y else 1.0

        scale_x = max_x if max_x > 1.0 else 1.0
        scale_y = max_y if max_y > 1.0 else 1.0

        for cx, cy in t_rows:
            try:
                norm_x = float(cx) / scale_x
                norm_y = float(cy) / scale_y
                r = min(GRID_SIZE - 1, max(0, int(norm_y * GRID_SIZE)))
                c = min(GRID_SIZE - 1, max(0, int(norm_x * GRID_SIZE)))
                grid_counts[r][c] += 1
            except (ValueError, TypeError):
                continue

        max_c = max(max(row) for row in grid_counts) or 1
        density_matrix = [[round(grid_counts[r][c] / max_c, 2) for c in range(GRID_SIZE)] for r in range(GRID_SIZE)]

        # Find top 3 spatial hotspots
        hotspots = []
        cell_points = []
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if grid_counts[r][c] > 0:
                    cell_points.append((grid_counts[r][c], r, c))
        cell_points.sort(reverse=True)
        for count, r, c in cell_points[:3]:
            hotspots.append(HotspotPoint(
                x=round((c + 0.5) / GRID_SIZE, 2),
                y=round((r + 0.5) / GRID_SIZE, 2),
                intensity=round(count / max_c, 2),
                hotspot_type="high_density"
            ))
    else:
        density_matrix = [[0.0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        hotspots = []

    return HeatmapResponse(
        feed_id=str(feed_id),
        lane_id=lane_id,
        time_window_start=now,
        time_window_end=now,
        grid_shape=[GRID_SIZE, GRID_SIZE],
        density_matrix=density_matrix,
        hotspots=hotspots
    )


# WebSocket connection manager to broadcast real-time updates to client dashboards
class WebSocketManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast_json(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                pass

ws_manager = WebSocketManager()

@router.websocket("/ws/v2/intelligence/{feed_id}")
async def websocket_v2_intelligence(websocket: WebSocket, feed_id: UUID):
    """Pushes real-time speed, count, and queue updates to connected dashboard clients."""
    await ws_manager.connect(websocket)
    logger_ws = logging.getLogger("WS_Intelligence")
    logger_ws.info(f"WebSocket client connected to feed: {feed_id}")
    
    # Run separate thread or check Redis Stream in a non-blocking way
    redis_local = redis.from_url(settings.REDIS_URL, protocol=2)
    stream_name = "intelligence_events"
    
    try:
        # Resolve latest event ID to avoid reading stale old records on connect
        stream_info = redis_local.xinfo_stream(stream_name) if redis_local.exists(stream_name) else None
        last_id = stream_info[b"last-entry"][0].decode() if stream_info else "0-0"
        
        while True:
            # Poll intelligence events from Redis
            events = redis_local.xread({stream_name: last_id}, count=20, block=2000)
            if events:
                for _, messages in events:
                    for msg_id, raw_msg in messages:
                        last_id = msg_id.decode()
                        event = {k.decode(): v.decode() for k, v in raw_msg.items()}
                        
                        # Filter by video/feed ID to isolate feed metrics
                        if event.get("feed_id") == str(feed_id):
                            await websocket.send_json(event)
            # Send dynamic heartbeats to prevent connection timeouts
            await websocket.send_json({"type": "heartbeat", "ts": time.time()})
            await asyncio.sleep(0.5)
            
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
        logger_ws.info(f"WebSocket client disconnected from feed: {feed_id}")
    except Exception as e:
        ws_manager.disconnect(websocket)
        logger_ws.error(f"WebSocket execution exception: {e}")


