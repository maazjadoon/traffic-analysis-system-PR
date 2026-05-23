import os
import cv2
import gc
import torch
import numpy as np
import redis
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Set
from uuid import UUID
from ultralytics import YOLO
import supervision as sv
from sqlalchemy.orm import Session
from sqlalchemy import create_engine, text

from app.core.config import settings
from app.ai.preprocess import preprocess_frame
from app.ai.tracker import TrafficTracker
from app.ai.line_cross import LineCrossingDetector

# Setup synchronous connection for background process db writes if async thread contention is a concern,
# but since Celery runs inside a separate synchronous worker, we use a standard synchronous engine
# to perform fast batch inserts during processing.
sync_engine = create_engine(settings.SYNC_DATABASE_URL, pool_pre_ping=True)

class TrafficPipeline:
    def __init__(self, video_id: UUID, db_session: Session):
        self.video_id = video_id
        self.db = db_session
        
        # Redis client for real-time progress & flow counter caching
        self.redis_client = redis.from_url(settings.REDIS_URL)
        
        # Ingest dynamic settings from database row
        self.video_settings = self._load_video_settings()
        self.is_live = self.video_settings.get("is_live", False)
        self.model_size = self.video_settings.get("model_size", 640)
        self.confidence_threshold = self.video_settings.get("confidence_threshold", settings.CONFIDENCE_THRESHOLD)
        self.frame_skip = self.video_settings.get("frame_skip", True)

        # Initialize YOLOv8 Model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.is_cuda = torch.cuda.is_available()
        self.model = YOLO(settings.YOLO_MODEL)
        
        # Move to GPU if available
        if self.is_cuda:
            self.model.to(self.device)
            
        # Tracker & Crossing Logic
        self.tracker = TrafficTracker()
        self.crossing_detector = LineCrossingDetector(debounce_frames=30)
        
        # COCO vehicle & pedestrian class IDs for standard YOLOv8 models.
        # 0=person (pedestrian), 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck.
        self.default_classes = {
            0: "pedestrian",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck"
        }
        # COCO class IDs that represent targets (passed to model.predict for efficiency)
        self.vehicle_class_ids = [0, 1, 2, 3, 5, 7]
        
        # Per-class confidence thresholds.
        # Bikes, motorcycles, and pedestrians use slightly lower relative thresholds
        # so they are not silently pre-filtered by NMS.
        self.class_conf_thresholds = {
            0: 0.35,   # pedestrian
            1: 0.25,   # bicycle
            3: 0.25,   # motorcycle
            2: self.confidence_threshold,   # car
            5: self.confidence_threshold,   # bus
            7: self.confidence_threshold,   # truck
        }
        # Use the lowest per-class threshold for model.predict() so YOLO's NMS
        # doesn't drop small objects before we even see them.
        self.model_min_conf = min(self.class_conf_thresholds.values())
        
        # Track histories for calculations
        # track_id -> list of (frame_no, (cx, cy), timestamp_ms)
        self.track_history: Dict[int, List[Tuple[int, Tuple[float, float], int]]] = {}
        
        # For merging re-ID tracking gaps
        # track_id -> (last_seen_frame, last_cx, last_cy, class_name)
        self.inactive_tracks: Dict[int, Tuple[int, float, float, str]] = {}
        
        # Active vehicle ORM UUID mappings: track_id -> vehicle_uuid
        self.track_uuid_map: Dict[int, UUID] = {}
        
        # Active track class mappings: track_id -> class_name
        self.track_class_map: Dict[int, str] = {}
        
        # Active track confidence history: track_id -> list of confidences
        self.track_conf_history: Dict[int, List[float]] = {}
        
        # Buffer collections for SQL batch writing
        self.trajectory_batch: List[Dict[str, Any]] = []
        self.crossing_batch: List[Dict[str, Any]] = []
        self.flow_batch: List[Dict[str, Any]] = []
        
        # Spatial polygon zone states
        self.vehicle_zone_occupancy: Dict[int, Set[UUID]] = {} # track_id -> active polygons
        self.vehicle_zone_history: Dict[int, List[UUID]] = {}   # track_id -> ordered path transitions
        
        # Local counts tracking for live HUD drawing
        self.crossing_counts: Dict[UUID, Dict[str, int]] = {}

        # Sequential display IDs (1-indexed) for rendered video labels.
        self._display_id_seq: int = 0
        self._display_id_map: Dict[int, int] = {}
        
        # supervision v0.14 API: BoxAnnotator.annotate() accepts labels= directly.
        # thickness=1 and text_scale=0.4 are tuned for 640p output frames.
        self.box_annotator = sv.BoxAnnotator(thickness=1, text_scale=0.4, text_thickness=1)
        
        # Fetch drawn polylines and polygons for this video
        self.paths = self._load_drawn_paths()

    def _load_video_settings(self) -> Dict[str, Any]:
        """Fetch custom processing configurations for this video from the database."""
        try:
            query = text("SELECT model_size, confidence_threshold, frame_skip, is_live FROM videos WHERE id = :video_id")
            row = self.db.execute(query, {"video_id": str(self.video_id)}).fetchone()
            if row:
                return {
                    "model_size": int(row[0]) if row[0] else 640,
                    "confidence_threshold": float(row[1]) if row[1] else settings.CONFIDENCE_THRESHOLD,
                    "frame_skip": bool(row[2]) if row[2] is not None else True,
                    "is_live": bool(row[3]) if row[3] is not None else False
                }
        except Exception as e:
            print(f"[Pipeline Setup Warning] Failed to query dynamic video settings: {e}")
        return {
            "model_size": 640,
            "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
            "frame_skip": True,
            "is_live": False
        }
        
    def _load_drawn_paths(self) -> List[Dict[str, Any]]:
        """Fetch drawn polylines and polygons for this video from DB"""
        query = text("""
            SELECT id, label, coordinates, direction_a_label, direction_b_label, is_polygon
            FROM drawn_paths
            WHERE video_id = :video_id
        """)
        rows = self.db.execute(
            query, 
            {"video_id": str(self.video_id)}
        ).fetchall()
        
        paths = []
        for r in rows:
            paths.append({
                "id": UUID(r[0]) if isinstance(r[0], str) else r[0],
                "label": r[1],
                "coordinates": r[2], # Already parsed JSON list of {x,y}
                "dir_a": r[3],
                "dir_b": r[4],
                "is_polygon": bool(r[5]) if len(r) > 5 and r[5] is not None else False
            })
        return paths

    def _update_progress(self, current_frame: int, total_frames: int, status: str = "processing"):
        """Save job state in Redis for API endpoints to read"""
        try:
            progress_pct = round((current_frame / max(1, total_frames)) * 100, 2)
            redis_key = f"video:status:{self.video_id}"
            self.redis_client.hset(redis_key, mapping={
                "status": status,
                "progress_pct": progress_pct,
                "current_frame": current_frame,
                "total_frames": total_frames
            })
            self.redis_client.expire(redis_key, 86400) # Expire status keys after 24 hrs
        except Exception as redis_err:
            print(f"[Redis Warning] Progress cache update failed: {redis_err}")

    def _increment_redis_count(self, path_id: UUID, direction: str, class_name: str):
        """Update crossing metric counts in Redis cache for instantaneous reads"""
        try:
            # Global counter per path + direction
            path_flow_key = f"traffic:count:{self.video_id}:{path_id}:{direction}"
            self.redis_client.incr(path_flow_key)
            
            # Grouped class breakdown counter per path + direction
            class_flow_key = f"traffic:count:{self.video_id}:{path_id}:{direction}:{class_name}"
            self.redis_client.incr(class_flow_key)
        except Exception as redis_err:
            print(f"[Redis Warning] Count increment failed: {redis_err}")

    def _merge_re_id_gaps(self, new_track_id: int, start_cx: float, start_cy: float, class_name: str, current_frame: int) -> int:
        """
        Merges disconnected track segments if the gap is under 30 frames 
        and spatial proximity is within 50px. Returns the old track_id if merged.
        """
        best_match_id = new_track_id
        min_dist = 50.0 # Pixels
        
        # Scan recent inactive tracks of same class
        to_remove = []
        for old_id, (last_frame, lx, ly, old_class) in self.inactive_tracks.items():
            # Prune tracks older than 90 frames
            if current_frame - last_frame > 90:
                to_remove.append(old_id)
                continue
                
            if old_class != class_name:
                continue
                
            frame_gap = current_frame - last_frame
            if frame_gap <= 30:
                # Euclidean distance
                dist = np.hypot(start_cx - lx, start_cy - ly)
                if dist < min_dist:
                    min_dist = dist
                    best_match_id = old_id
                    
        for old_id in to_remove:
            self.inactive_tracks.pop(old_id, None)
            
        return best_match_id

    def _is_stationary(self, track_id: int, cx: float, cy: float, frame_no: int) -> bool:
        """
        Returns true if the vehicle track has remained stationary (< 3 pixels displacement)
        over the last 200 analyzed frames. Uses a higher tolerance than before because
        bikes and motorcycles move less than cars and were being incorrectly suppressed.
        """
        history = self.track_history.get(track_id, [])
        if len(history) < 100:  # Need enough frames to be sure
            return False
            
        # Get point from ~100 steps back
        _, (old_cx, old_cy), _ = history[-100]
        displacement = np.hypot(cx - old_cx, cy - old_cy)
        
        # Only suppress if virtually immobile (< 3px in 100 processed frames)
        return displacement < 3.0

    def _flush_batches(self):
        """Batch inserts trajectory points, path crossings, and transitions to PostgreSQL."""
        if self.trajectory_batch:
            self.db.execute(
                text("INSERT INTO trajectories (vehicle_id, frame_no, cx, cy, timestamp_ms) "
                     "VALUES (:vehicle_id, :frame_no, :cx, :cy, :timestamp_ms)"),
                self.trajectory_batch
            )
            self.db.commit()
            self.trajectory_batch.clear()

        if self.crossing_batch:
            self.db.execute(
                text("INSERT INTO path_crossings (id, vehicle_id, path_id, direction, frame_no, crossed_at) "
                     "VALUES (:id, :vehicle_id, :path_id, :direction, :frame_no, :crossed_at)"),
                self.crossing_batch
            )
            self.db.commit()
            self.crossing_batch.clear()

        if self.flow_batch:
            self.db.execute(
                text("INSERT INTO path_flow (id, vehicle_id, from_path_id, to_path_id, crossed_at) "
                     "VALUES (:id, :vehicle_id, :from_path_id, :to_path_id, :crossed_at)"),
                self.flow_batch
            )
            self.db.commit()
            self.flow_batch.clear()

    def point_in_polygon(self, cx: float, cy: float, polygon_coords: List[Dict[str, float]]) -> bool:
        """
        Ray-casting Point-In-Polygon (PIP) algorithm to determine if vehicle center (cx, cy)
        lies inside a closed polygon zone.
        """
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

    def process(self, video_path: str, stride: int = None) -> Dict[str, Any]:
        """Main processing loop with production-grade dynamic resolution, OCR, and spatial logic"""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found at {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration_sec = total_frames / max(1.0, fps)
        
        # Clean slate: Delete existing vehicles (cascades to trajectories & path crossings)
        self.db.execute(
            text("DELETE FROM vehicles WHERE video_id = :video_id"),
            {"video_id": str(self.video_id)}
        )
        self.db.commit()
        
        # Save basic metadata to video table
        self.db.execute(
            text("UPDATE videos SET fps = :fps, duration_sec = :duration_sec, frame_count = :frame_count, status = 'processing' WHERE id = :id"),
            {"fps": fps, "duration_sec": duration_sec, "frame_count": total_frames, "id": str(self.video_id)}
        )
        self.db.commit()

        # Compute target processing dimensions based on dynamic model size (640 vs 1280)
        orig_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        target_imgsz = self.model_size
        scale = min(target_imgsz / orig_width, target_imgsz / orig_height, 1.0)  # never upscale
        # Dimensions must be even numbers for H.264 encoder
        width  = int(orig_width  * scale) & ~1
        height = int(orig_height * scale) & ~1
        needs_resize = (width != orig_width or height != orig_height)
        print(f"[Pipeline] Processing size: {orig_width}x{orig_height} -> {width}x{height} (scale={scale:.3f})")

        # Ingest start wall-clock timestamp using OCR (from frame 1)
        from app.ai.ocr import timestamp_extractor
        ret_ocr, first_frame = cap.read()
        if ret_ocr:
            if needs_resize:
                first_frame_resized = cv2.resize(first_frame, (width, height), interpolation=cv2.INTER_LINEAR)
                self.start_wall_clock = timestamp_extractor.extract_start_timestamp(first_frame_resized)
            else:
                self.start_wall_clock = timestamp_extractor.extract_start_timestamp(first_frame)
        else:
            self.start_wall_clock = datetime.now()
        
        # Rewind cap to start from 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        processed_dir = os.path.join("storage", "processed_videos")
        os.makedirs(processed_dir, exist_ok=True)
        processed_path = os.path.join(processed_dir, f"{self.video_id}.mp4")
        
        # Write frames using mp4v
        tmp_path = os.path.join(processed_dir, f"{self.video_id}_tmp.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))
        if not video_writer.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))

        # Scale normalized coordinates (0.0-1.0) to actual video pixel dimensions.
        for p in self.paths:
            scaled_coords = []
            for pt in p["coordinates"]:
                scaled_coords.append({"x": float(pt["x"]) * width, "y": float(pt["y"]) * height})
            p["coordinates"] = scaled_coords

        frame_no = 0
        processed_frame_count = 0
        last_annotated_frame = None
        
        # Determine effective frame skipping
        effective_stride = stride if stride is not None else (2 if self.frame_skip else 1)
        print(f"[Pipeline] Processing with Frame Stride = {effective_stride}")
        
        if not self.paths:
            print(f"[Warning] Video {self.video_id} processed with 0 drawn paths. No crossings will be counted.")

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break  # Video completed
                    
                frame_no += 1
                
                # Check frame stride constraints - write raw frame for skipped frames
                if frame_no % effective_stride != 0:
                    if last_annotated_frame is not None:
                        video_writer.write(last_annotated_frame)
                    else:
                        if needs_resize:
                            video_writer.write(cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR))
                        else:
                            video_writer.write(frame)
                    continue

                if needs_resize:
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                
                processed_frame_count += 1
                timestamp_ms = int((frame_no / max(1.0, fps)) * 1000)
                
                # Calculate precise wall-clock time
                frame_wall_clock = self.start_wall_clock + timedelta(seconds=(frame_no / max(1.0, fps)))
                
                # 1. Image Pre-processing (Conditional CLAHE for low light)
                enhanced_frame, enhanced_applied = preprocess_frame(frame, brightness_threshold=70.0)
                
                # 2. YOLO v8 Inference
                try:
                    results = self.model.predict(
                        enhanced_frame,
                        device=self.device,
                        half=self.is_cuda,
                        verbose=False,
                        classes=self.vehicle_class_ids,
                        conf=self.model_min_conf
                    )
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and self.is_cuda:
                        print("[GPU-OOM] CUDA Out of Memory! Falling back to CPU.")
                        torch.cuda.empty_cache()
                        gc.collect()
                        self.device = "cpu"
                        self.is_cuda = False
                        self.model.to("cpu")
                        results = self.model.predict(
                            enhanced_frame,
                            device="cpu",
                            half=False,
                            verbose=False,
                            classes=self.vehicle_class_ids,
                            conf=self.model_min_conf
                        )
                    else:
                        raise e

                result = results[0]
                boxes = result.boxes
                det_xyxy = []
                det_conf = []
                det_class = []
                
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())

                    if result.names and cls_id in result.names:
                        class_name = result.names[cls_id]
                    else:
                        class_name = self.default_classes.get(cls_id, "vehicle")

                    if class_name == "motorbike":
                        class_name = "motorcycle"
                    elif class_name == "person":
                        class_name = "pedestrian"

                    # Dynamic confidence check
                    required_conf = self.class_conf_thresholds.get(cls_id, self.confidence_threshold)
                    if conf < required_conf:
                        continue

                    # Dynamic taxi classifier check (yellow HSV check on car bounding boxes)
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
                                # Replace class ID with a dummy or keep standard
                                # We can log as taxi class dynamically!

                    vehicle_classes = {
                        "car", "motorcycle", "bus", "truck", "bicycle",
                        "rickshaw", "auto", "tractor", "vehicle", "motorbike", "pedestrian", "taxi"
                    }
                    if class_name not in vehicle_classes:
                        continue

                    det_xyxy.append([x1, y1, x2, y2])
                    det_conf.append(conf)
                    det_class.append(cls_id)
                
                # No detections: render background zones and lines
                if len(det_xyxy) == 0:
                    no_det_frame = frame.copy()
                    for p in self.paths:
                        coords = p["coordinates"]
                        if len(coords) >= 2:
                            pts = np.array([[int(pt["x"]), int(pt["y"])] for pt in coords], dtype=np.int32)
                            is_poly = p.get("is_polygon", False)
                            if is_poly:
                                cv2.polylines(no_det_frame, [pts], isClosed=True, color=(0, 229, 255), thickness=2)
                                overlay = no_det_frame.copy()
                                cv2.fillPoly(overlay, [pts], color=(0, 229, 255))
                                cv2.addWeighted(overlay, 0.15, no_det_frame, 0.85, 0, no_det_frame)
                            else:
                                cv2.polylines(no_det_frame, [pts], isClosed=False, color=(255, 0, 255), thickness=3)
                            cv2.putText(no_det_frame, p["label"],
                                        (int(coords[0]["x"]), int(coords[0]["y"]) - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 229, 255) if is_poly else (255, 0, 255), 2)
                    video_writer.write(no_det_frame)
                    last_annotated_frame = no_det_frame
                    self._update_progress(frame_no, total_frames)
                    continue

                # 3. Track Update
                detections = sv.Detections(
                    xyxy=np.array(det_xyxy, dtype=np.float32),
                    confidence=np.array(det_conf, dtype=np.float32),
                    class_id=np.array(det_class, dtype=np.int32)
                )
                tracked = self.tracker.update(detections)
                
                for idx in range(len(tracked)):
                    tracker_id = int(tracked.tracker_id[idx])
                    conf = float(tracked.confidence[idx])
                    cls_id = int(tracked.class_id[idx])
                    
                    x1, y1, x2, y2 = tracked.xyxy[idx]
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    
                    if result.names and cls_id in result.names:
                        class_name = result.names[cls_id]
                    else:
                        class_name = self.default_classes.get(cls_id, "vehicle")

                    if class_name == "motorbike":
                        class_name = "motorcycle"
                    elif class_name == "person":
                        class_name = "pedestrian"

                    # Double check taxi color in tracking step to maintain consistency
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

                    raw_tracker_id = tracker_id

                    # Handle tracking gap Re-ID merges
                    if tracker_id not in self.track_uuid_map:
                        merged_id = self._merge_re_id_gaps(tracker_id, cx, cy, class_name, frame_no)
                        if merged_id != tracker_id:
                            print(f"[RE-ID MERGE] Merging tracker {tracker_id} into previous track {merged_id}")
                            self.inactive_tracks.pop(merged_id, None)
                            tracker_id = merged_id

                    self.track_class_map[tracker_id] = class_name
                    self.track_conf_history.setdefault(tracker_id, []).append(conf)

                    if self._is_stationary(tracker_id, cx, cy, frame_no):
                        self.inactive_tracks[tracker_id] = (frame_no, cx, cy, class_name)
                        continue

                    # Insert vehicle database row if first seen
                    if tracker_id not in self.track_uuid_map:
                        vehicle_uuid = str(UUID(bytes=os.urandom(16)))
                        db_result = self.db.execute(
                            text("INSERT INTO vehicles (id, video_id, track_id, class_name, confidence_avg, first_seen_frame) "
                            "VALUES (:id, :video_id, :track_id, :class_name, :confidence_avg, :first_seen_frame) "
                            "ON CONFLICT (video_id, track_id) DO UPDATE SET last_seen_frame = EXCLUDED.first_seen_frame "
                            "RETURNING id"),
                            {
                                "id": vehicle_uuid,
                                "video_id": str(self.video_id),
                                "track_id": tracker_id,
                                "class_name": class_name,
                                "confidence_avg": conf,
                                "first_seen_frame": frame_no
                            }
                        ).fetchone()
                        self.db.commit()
                        vehicle_uuid = str(db_result[0])
                        self.track_uuid_map[tracker_id] = vehicle_uuid
                    else:
                        vehicle_uuid = self.track_uuid_map[tracker_id]
                        self.db.execute(
                            text("UPDATE vehicles SET last_seen_frame = :frame_no, confidence_avg = :avg_conf WHERE id = :id"),
                            {
                                "frame_no": frame_no,
                                "avg_conf": float(np.mean(self.track_conf_history[tracker_id])),
                                "id": str(vehicle_uuid)
                            }
                        )
                        self.db.commit()

                    if raw_tracker_id != tracker_id:
                        self.track_uuid_map[raw_tracker_id] = vehicle_uuid

                    if tracker_id not in self._display_id_map:
                        self._display_id_seq += 1
                        self._display_id_map[tracker_id] = self._display_id_seq
                    if raw_tracker_id not in self._display_id_map:
                        self._display_id_map[raw_tracker_id] = self._display_id_map[tracker_id]

                    # Save trajectory batch point
                    if frame_no % 5 == 0:
                        self.trajectory_batch.append({
                            "vehicle_id": str(vehicle_uuid),
                            "frame_no": frame_no,
                            "cx": cx,
                            "cy": cy,
                            "timestamp_ms": timestamp_ms
                        })

                    # Spatial Zoning containment vs Line Crossing
                    for p in self.paths:
                        is_poly = p.get("is_polygon", False)
                        
                        if is_poly:
                            # Ray casting point-in-polygon containment
                            inside = self.point_in_polygon(cx, cy, p["coordinates"])
                            active_set = self.vehicle_zone_occupancy.setdefault(tracker_id, set())
                            
                            if inside:
                                if p["id"] not in active_set:
                                    # Entry Crossing!
                                    active_set.add(p["id"])
                                    history_list = self.vehicle_zone_history.setdefault(tracker_id, [])
                                    
                                    self.crossing_batch.append({
                                        "id": str(UUID(bytes=os.urandom(16))),
                                        "vehicle_id": str(vehicle_uuid),
                                        "path_id": str(p["id"]),
                                        "direction": "A_TO_B",
                                        "frame_no": frame_no,
                                        "crossed_at": frame_wall_clock
                                    })
                                    
                                    self.crossing_counts.setdefault(p["id"], {"A_TO_B": 0, "B_TO_A": 0})
                                    self.crossing_counts[p["id"]]["A_TO_B"] += 1
                                    self._increment_redis_count(p["id"], "A_TO_B", class_name)
                                    
                                    # Zone Flow Turn intelligence transition!
                                    if history_list:
                                        from_path_id = history_list[-1]
                                        self.flow_batch.append({
                                            "id": str(UUID(bytes=os.urandom(16))),
                                            "vehicle_id": str(vehicle_uuid),
                                            "from_path_id": str(from_path_id),
                                            "to_path_id": str(p["id"]),
                                            "crossed_at": frame_wall_clock
                                        })
                                        print(f"[FLOW TRANSITION] Vehicle {tracker_id} ({class_name}) moved from {from_path_id} to {p['id']}")
                                        
                                    history_list.append(p["id"])
                            else:
                                if p["id"] in active_set:
                                    # Exit Crossing!
                                    active_set.remove(p["id"])
                                    self.crossing_batch.append({
                                        "id": str(UUID(bytes=os.urandom(16))),
                                        "vehicle_id": str(vehicle_uuid),
                                        "path_id": str(p["id"]),
                                        "direction": "B_TO_A",
                                        "frame_no": frame_no,
                                        "crossed_at": frame_wall_clock
                                    })
                                    self.crossing_counts.setdefault(p["id"], {"A_TO_B": 0, "B_TO_A": 0})
                                    self.crossing_counts[p["id"]]["B_TO_A"] += 1
                                    self._increment_redis_count(p["id"], "B_TO_A", class_name)
                        else:
                            # Standard polyline gate logic
                            history = self.track_history.get(tracker_id, [])
                            if history:
                                prev_frame, prev_pt, prev_ts = history[-1]
                                crossing_dir = self.crossing_detector.detect_crossing(
                                    track_id=tracker_id,
                                    prev_pt=prev_pt,
                                    curr_pt=(cx, cy),
                                    path_id=p["id"],
                                    polyline_pts=p["coordinates"],
                                    frame_no=frame_no
                                )
                                if crossing_dir:
                                    self.crossing_batch.append({
                                        "id": str(UUID(bytes=os.urandom(16))),
                                        "vehicle_id": str(vehicle_uuid),
                                        "path_id": str(p["id"]),
                                        "direction": crossing_dir,
                                        "frame_no": frame_no,
                                        "crossed_at": frame_wall_clock
                                    })
                                    self.crossing_counts.setdefault(p["id"], {"A_TO_B": 0, "B_TO_A": 0})
                                    self.crossing_counts[p["id"]][crossing_dir] += 1
                                    self._increment_redis_count(p["id"], crossing_dir, class_name)
                    
                    self.track_history.setdefault(tracker_id, []).append((frame_no, (cx, cy), timestamp_ms))
                    self.inactive_tracks[tracker_id] = (frame_no, cx, cy, class_name)

                # 8. Visual overlays
                annotated_frame = frame.copy()
                
                # Draw lines and zones
                for p in self.paths:
                    coords = p["coordinates"]
                    if len(coords) >= 2:
                        pts = np.array([[int(pt["x"]), int(pt["y"])] for pt in coords], dtype=np.int32)
                        is_poly = p.get("is_polygon", False)
                        if is_poly:
                            cv2.polylines(annotated_frame, [pts], isClosed=True, color=(0, 229, 255), thickness=2)
                            overlay = annotated_frame.copy()
                            cv2.fillPoly(overlay, [pts], color=(0, 229, 255))
                            cv2.addWeighted(overlay, 0.15, annotated_frame, 0.85, 0, annotated_frame)
                        else:
                            cv2.polylines(annotated_frame, [pts], isClosed=False, color=(255, 0, 255), thickness=3)
                        
                        cv2.putText(annotated_frame, p["label"], (int(coords[0]["x"]), int(coords[0]["y"]) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 229, 255) if is_poly else (255, 0, 255), 2)
                
                # Draw bounding boxes
                if len(tracked) > 0:
                    labels = []
                    for idx in range(len(tracked)):
                        t_id = int(tracked.tracker_id[idx])
                        cls_id = int(tracked.class_id[idx])
                        conf = float(tracked.confidence[idx])
                        class_name = self.track_class_map.get(t_id, "vehicle")
                        disp_id = self._display_id_map.get(t_id, t_id)
                        labels.append(f"#{disp_id} {class_name} {conf:.2f}")
                    
                    annotated_frame = self.box_annotator.annotate(
                        scene=annotated_frame, detections=tracked, labels=labels
                    )
                
                # Draw Counts HUD
                num_paths = len(self.paths)
                if num_paths > 0:
                    hud_w  = min(190, width // 3)
                    line_h = 16
                    hud_h  = 28 + line_h * num_paths + 4
                    hud_x1 = width  - hud_w - 5
                    hud_y1 = 5
                    hud_x2 = width  - 5
                    hud_y2 = min(height - 4, hud_y1 + hud_h)

                    overlay = annotated_frame.copy()
                    cv2.rectangle(overlay, (hud_x1, hud_y1), (hud_x2, hud_y2), (15, 15, 25), -1)
                    cv2.rectangle(overlay, (hud_x1, hud_y1), (hud_x2, hud_y2), (139, 92, 246), 1)
                    roi    = annotated_frame[hud_y1:hud_y2, hud_x1:hud_x2]
                    ov_roi = overlay[hud_y1:hud_y2, hud_x1:hud_x2]
                    if roi.shape == ov_roi.shape and roi.size > 0:
                        annotated_frame[hud_y1:hud_y2, hud_x1:hud_x2] = cv2.addWeighted(
                            ov_roi, 0.75, roi, 0.25, 0
                        )

                    cv2.putText(annotated_frame, "Crossings / Zones", (hud_x1 + 5, hud_y1 + 13),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 170, 255), 1, cv2.LINE_AA)
                    cv2.line(annotated_frame, (hud_x1 + 3, hud_y1 + 17), (hud_x2 - 3, hud_y1 + 17), (80, 60, 130), 1)

                    for i, p in enumerate(self.paths):
                        p_id = p["id"]
                        counts = self.crossing_counts.get(p_id, {"A_TO_B": 0, "B_TO_A": 0})
                        is_poly = p.get("is_polygon", False)
                        if is_poly:
                            da = "In"
                            db_ = "Out"
                        else:
                            da = (p.get("dir_a") or "A")[:8]
                            db_ = (p.get("dir_b") or "B")[:8]
                        txt = f"{p['label']}: {da}={counts['A_TO_B']} {db_}={counts['B_TO_A']}"
                        y_pos = hud_y1 + 28 + i * line_h
                        if y_pos < hud_y2 - 2:
                            cv2.putText(annotated_frame, txt, (hud_x1 + 5, y_pos),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 200), 1, cv2.LINE_AA)
                
                # Write and cache last frame
                video_writer.write(annotated_frame)
                last_annotated_frame = annotated_frame

                if processed_frame_count % 30 == 0:
                    self._flush_batches()

                if frame_no % 10 == 0:
                    self._update_progress(frame_no, total_frames)

            self._flush_batches()
            self._update_progress(total_frames, total_frames, status="done")
            
            self.db.execute(
                text("UPDATE videos SET status = 'done', processed_at = :now WHERE id = :id"),
                {"now": datetime.utcnow(), "id": str(self.video_id)}
            )
            self.db.commit()

        except Exception as e:
            try:
                self.db.rollback()
                self._update_progress(frame_no, total_frames, status="failed")
                self.db.execute(
                    text("UPDATE videos SET status = 'failed' WHERE id = :id"),
                    {"id": str(self.video_id)}
                )
                self.db.commit()
            except Exception as db_err:
                print(f"[Pipeline Fail-Safe] DB Exception: {db_err}")
            raise e
        finally:
            cap.release()
            if 'video_writer' in locals() and video_writer is not None:
                video_writer.release()
                video_writer = None
                gc.collect()

            try:
                import subprocess, time as _time
                def _safe_replace(src: str, dst: str, retries: int = 8, delay: float = 0.5):
                    for attempt in range(retries):
                        try:
                            os.replace(src, dst)
                            return
                        except PermissionError:
                            if attempt < retries - 1:
                                _time.sleep(delay)
                            else:
                                raise

                if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                    ffmpeg_result = subprocess.run(
                        [
                            "ffmpeg", "-y",
                            "-i", tmp_path,
                            "-vcodec", "libx264",
                            "-pix_fmt", "yuv420p",
                            "-crf", "23",
                            "-preset", "fast",
                            "-movflags", "+faststart",
                            processed_path
                        ],
                        capture_output=True,
                        timeout=300
                    )
                    if ffmpeg_result.returncode == 0:
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass
                        print(f"[Pipeline] ffmpeg re-encode OK -> {processed_path}")
                    else:
                        print(f"[Pipeline] ffmpeg failed (rc={ffmpeg_result.returncode}), using raw mp4v")
                        _safe_replace(tmp_path, processed_path)
                elif os.path.exists(tmp_path):
                    _safe_replace(tmp_path, processed_path)

            except (FileNotFoundError, subprocess.TimeoutExpired) as ffmpeg_err:
                print(f"[Pipeline] ffmpeg unavailable ({ffmpeg_err}), using raw mp4v")
                if os.path.exists(tmp_path):
                    try:
                        _safe_replace(tmp_path, processed_path)
                    except Exception as e:
                        print(f"[Pipeline] Final file rename failed: {e}")

            torch.cuda.empty_cache()
            gc.collect()

        return {
            "video_id": self.video_id,
            "total_frames": total_frames,
            "processed_frames": processed_frame_count,
            "fps": fps,
            "duration": duration_sec
        }
