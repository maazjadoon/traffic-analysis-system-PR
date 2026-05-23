import os
import cv2
import gc
import torch
import numpy as np
import redis
from datetime import datetime
from typing import Dict, List, Tuple, Any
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
        
        # COCO vehicle class IDs for standard YOLOv8 models.
        # Used as a fallback only when result.names is unavailable.
        # result.names is ALWAYS preferred as it is authoritative for the loaded model.
        # Standard COCO 80-class dataset uses 0-indexed class IDs:
        # 1=bicycle, 2=car, 3=motorcycle, 5=bus, 6=train, 7=truck
        # We ONLY want vehicle classes, so train (6) is intentionally excluded.
        self.default_classes = {
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck"
        }
        # COCO class IDs that represent vehicles (passed to model.predict for efficiency)
        # Explicitly excludes train (6), person (0), and all non-vehicle classes.
        self.vehicle_class_ids = [1, 2, 3, 5, 7]
        
        # Per-class confidence thresholds.
        # Bikes and motorcycles are small / occluded objects — YOLOv8s scores them
        # in the 0.25–0.40 range even when clearly visible. Using the same threshold
        # as cars (0.45) causes them to be silently dropped at the NMS stage.
        self.class_conf_thresholds = {
            1: 0.25,   # bicycle
            3: 0.25,   # motorcycle
            2: settings.CONFIDENCE_THRESHOLD,   # car
            5: settings.CONFIDENCE_THRESHOLD,   # bus
            7: settings.CONFIDENCE_THRESHOLD,   # truck
        }
        # Use the lowest per-class threshold for model.predict() so YOLO's NMS
        # doesn't drop bikes before we even see them.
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
        
        # Local counts tracking for live HUD drawing
        self.crossing_counts: Dict[UUID, Dict[str, int]] = {}

        # Sequential display IDs (1-indexed) for rendered video labels.
        # ByteTrack's internal IDs increment globally and reach large numbers in
        # dense traffic. These map ByteTrack ID -> clean #1, #2, #3 … labels.
        self._display_id_seq: int = 0
        self._display_id_map: Dict[int, int] = {}
        
        # supervision v0.14 API: BoxAnnotator.annotate() accepts labels= directly.
        # LabelAnnotator was added in later versions — do NOT use it here.
        # thickness=1 and text_scale=0.4 are tuned for 640p output frames.
        self.box_annotator = sv.BoxAnnotator(thickness=1, text_scale=0.4, text_thickness=1)
        
        # Fetch drawn polylines for this video
        self.paths = self._load_drawn_paths()
        
    def _load_drawn_paths(self) -> List[Dict[str, Any]]:
        """Fetch drawn polylines for this video from DB"""
        query = text("""
            SELECT id, label, coordinates, direction_a_label, direction_b_label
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
                "dir_b": r[4]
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
        """Batch inserts trajectory points and path crossings to PostgreSQL.

        Uses self.db (the same session that inserted the vehicle rows) so that
        FK references to vehicles are always visible — no cross-connection
        visibility issues that caused ForeignKeyViolation errors.
        """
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
                text("INSERT INTO path_crossings (id, vehicle_id, path_id, direction, frame_no) "
                     "VALUES (:id, :vehicle_id, :path_id, :direction, :frame_no)"),
                self.crossing_batch
            )
            self.db.commit()
            self.crossing_batch.clear()

    def process(self, video_path: str, stride: int = 2) -> Dict[str, Any]:
        """Main processing loop"""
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

        # Compute target processing dimensions — resize so the longest side = TARGET_IMGSZ.
        # YOLO internally resizes to 640 anyway, so processing at full 1080p/4K resolution
        # wastes memory and decode time with zero accuracy benefit.
        orig_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        target_imgsz = settings.TARGET_IMGSZ  # default 640
        scale = min(target_imgsz / orig_width, target_imgsz / orig_height, 1.0)  # never upscale
        # Dimensions must be even numbers for H.264 encoder
        width  = int(orig_width  * scale) & ~1
        height = int(orig_height * scale) & ~1
        needs_resize = (width != orig_width or height != orig_height)
        print(f"[Pipeline] Frame size: {orig_width}x{orig_height} -> {width}x{height} (scale={scale:.3f})")

        processed_dir = os.path.join("storage", "processed_videos")
        os.makedirs(processed_dir, exist_ok=True)
        processed_path = os.path.join(processed_dir, f"{self.video_id}.mp4")
        
        # Write frames using mp4v (universally available).
        # After writing we re-encode with ffmpeg to H.264 for browser compatibility.
        tmp_path = os.path.join(processed_dir, f"{self.video_id}_tmp.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))
        if not video_writer.isOpened():
            # Last-resort: try XVID
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))

        # Scale normalized gate coordinates (0.0-1.0) to actual video pixel dimensions.
        # Coordinates are stored as fractions of the canvas size; multiply by video
        # frame size so polylines are drawn in the correct pixel positions.
        for p in self.paths:
            scaled_coords = []
            for pt in p["coordinates"]:
                scaled_coords.append({"x": float(pt["x"]) * width, "y": float(pt["y"]) * height})
            p["coordinates"] = scaled_coords

        frame_no = 0
        processed_frame_count = 0
        # Holds last written annotated frame so stride-skipped frames are filled
        last_annotated_frame = None
        
        # Setup line warnings
        if not self.paths:
            print(f"[Warning] Video {self.video_id} processed with 0 drawn paths. No crossings will be counted.")

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break  # Video completed or frame corrupted

                # Resize frame to target processing resolution before anything else.
                # This shrinks 1080p/4K frames to 640p so all downstream ops
                # (CLAHE, YOLO, annotation, writing) run on smaller data.
                if needs_resize:
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                    
                frame_no += 1
                
                # Check frame stride constraints - write raw frame for skipped frames
                # to avoid black gaps in output video.
                if frame_no % stride != 0:
                    if last_annotated_frame is not None:
                        video_writer.write(last_annotated_frame)
                    else:
                        video_writer.write(frame)
                    continue
                
                processed_frame_count += 1
                timestamp_ms = int((frame_no / max(1.0, fps)) * 1000)
                
                # 1. Image Pre-processing (Conditional CLAHE for low light)
                enhanced_frame, enhanced_applied = preprocess_frame(frame, brightness_threshold=70.0)
                
                # 2. YOLO v8 Inference (CPU Fallback protection)
                try:
                    # Run half precision if on GPU.
                    # Pass vehicle class IDs so YOLO skips non-vehicle NMS entirely (faster).
                    results = self.model.predict(
                        enhanced_frame,
                        device=self.device,
                        half=self.is_cuda,
                        verbose=False,
                        classes=self.vehicle_class_ids,
                        conf=self.model_min_conf  # use lowest per-class threshold
                    )
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and self.is_cuda:
                        print("[GPU-OOM] CUDA Out of Memory during inference! Clearing cache and falling back to CPU.")
                        torch.cuda.empty_cache()
                        gc.collect()
                        self.device = "cpu"
                        self.is_cuda = False
                        self.model.to("cpu")
                        # Retry on CPU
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
                
                # Filter classes corresponding to cars, motorcycles, trucks, buses, bicycles
                # Support custom classes dynamically (e.g. Rickshaws)
                boxes = result.boxes
                det_xyxy = []
                det_conf = []
                det_class = []
                
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())

                    # Always use result.names as the authoritative class name source.
                    # It reflects the actual loaded model weights (handles custom datasets).
                    # Fall back to default_classes only if result.names is unavailable.
                    if result.names and cls_id in result.names:
                        class_name = result.names[cls_id]
                    else:
                        class_name = self.default_classes.get(cls_id, "vehicle")

                    # Normalize aliases (some weights use 'motorbike' instead of 'motorcycle')
                    if class_name == "motorbike":
                        class_name = "motorcycle"

                    # Apply per-class confidence threshold.
                    # IMPORTANT: do NOT apply the global CONFIDENCE_THRESHOLD here — bikes
                    # and motorcycles use a lower per-class threshold (0.25) and would be
                    # silently dropped if checked against the global 0.45 threshold first.
                    # self.model_min_conf (the lowest per-class value) was already passed to
                    # model.predict() so YOLO's NMS has not pre-filtered them.
                    required_conf = self.class_conf_thresholds.get(cls_id, settings.CONFIDENCE_THRESHOLD)
                    if conf < required_conf:
                        continue

                    # Skip non-vehicle classes (persons, animals, etc.)
                    vehicle_classes = {
                        "car", "motorcycle", "bus", "truck", "bicycle",
                        "rickshaw", "auto", "tractor", "vehicle", "motorbike"
                    }
                    if class_name not in vehicle_classes:
                        continue

                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    det_xyxy.append([x1, y1, x2, y2])
                    det_conf.append(conf)
                    det_class.append(cls_id)
                
                # Skip tracker update if 0 detections — but still write the frame
                # (with gates drawn) so the output video has no black gaps.
                if len(det_xyxy) == 0:
                    no_det_frame = frame.copy()
                    for p in self.paths:
                        coords = p["coordinates"]
                        if len(coords) >= 2:
                            pts = np.array([[int(pt["x"]), int(pt["y"])] for pt in coords], dtype=np.int32)
                            cv2.polylines(no_det_frame, [pts], isClosed=False, color=(255, 0, 255), thickness=3)
                            cv2.putText(no_det_frame, p["label"],
                                        (int(coords[0]["x"]), int(coords[0]["y"]) - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                    video_writer.write(no_det_frame)
                    last_annotated_frame = no_det_frame
                    self._update_progress(frame_no, total_frames)
                    continue

                # 3. Create SV detections for ByteTrack
                detections = sv.Detections(
                    xyxy=np.array(det_xyxy, dtype=np.float32),
                    confidence=np.array(det_conf, dtype=np.float32),
                    class_id=np.array(det_class, dtype=np.int32)
                )
                
                # 4. Update Tracker
                tracked = self.tracker.update(detections)
                
                # Iterate through active tracked targets
                for idx in range(len(tracked)):
                    tracker_id = int(tracked.tracker_id[idx])
                    conf = float(tracked.confidence[idx])
                    cls_id = int(tracked.class_id[idx])
                    
                    x1, y1, x2, y2 = tracked.xyxy[idx]
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    
                    # Use result.names as authoritative source
                    if result.names and cls_id in result.names:
                        class_name = result.names[cls_id]
                    else:
                        class_name = self.default_classes.get(cls_id, "vehicle")

                    # Save the raw ByteTrack ID *before* any Re-ID merge.
                    # After vehicle_uuid is resolved we register it in track_uuid_map
                    # so future frames skip the merge lookup entirely (eliminates the
                    # repeated "Merging tracker X into Y" log spam).
                    raw_tracker_id = tracker_id

                    # 5. Handle tracking Re-ID gap merges
                    # If this tracker ID is new, check if we can merge it with a recently lost track
                    if tracker_id not in self.track_uuid_map:
                        merged_id = self._merge_re_id_gaps(tracker_id, cx, cy, class_name, frame_no)
                        if merged_id != tracker_id:
                            # Re-map tracker ID to merge database records
                            print(f"[RE-ID MERGE] Merging tracker {tracker_id} into previous track {merged_id}")
                            # Remove from inactive tracking pool
                            self.inactive_tracks.pop(merged_id, None)
                            tracker_id = merged_id

                    # Store track metadata maps
                    self.track_class_map[tracker_id] = class_name
                    self.track_conf_history.setdefault(tracker_id, []).append(conf)

                    # 6. Stationary exclusion checks
                    if self._is_stationary(tracker_id, cx, cy, frame_no):
                        # Add to inactive list to flag as parked/inactive, do not run line crossing
                        self.inactive_tracks[tracker_id] = (frame_no, cx, cy, class_name)
                        continue

                    # Insert vehicle metadata record to DB if first seen
                    if tracker_id not in self.track_uuid_map:
                        vehicle_uuid = uuid_v4 = os.urandom(16)
                        # We format as standard UUID string for database engine inserts
                        vehicle_uuid = str(UUID(bytes=uuid_v4))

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
                        # Update last seen frame
                        self.db.execute(
                            text("UPDATE vehicles SET last_seen_frame = :frame_no, confidence_avg = :avg_conf WHERE id = :id"),
                            {
                                "frame_no": frame_no,
                                "avg_conf": float(np.mean(self.track_conf_history[tracker_id])),
                                "id": str(vehicle_uuid)
                            }
                        )
                        self.db.commit()

                    # Register the raw ByteTrack ID so the merge lookup is skipped
                    # on every subsequent frame this ByteTrack ID appears.
                    if raw_tracker_id != tracker_id:
                        self.track_uuid_map[raw_tracker_id] = vehicle_uuid

                    # Assign sequential display ID (first time the resolved track is seen).
                    # Raw ByteTrack IDs restart from large numbers after Re-ID gaps —
                    # mapping them to 1, 2, 3 … keeps labels human-readable.
                    if tracker_id not in self._display_id_map:
                        self._display_id_seq += 1
                        self._display_id_map[tracker_id] = self._display_id_seq
                    # Mirror the same display ID onto the raw ByteTrack ID
                    if raw_tracker_id not in self._display_id_map:
                        self._display_id_map[raw_tracker_id] = self._display_id_map[tracker_id]

                    # Save trajectory points in batch
                    # Store trajectory point every 5th frame to conserve disk space
                    if frame_no % 5 == 0:
                        self.trajectory_batch.append({
                            "vehicle_id": str(vehicle_uuid),
                            "frame_no": frame_no,
                            "cx": cx,
                            "cy": cy,
                            "timestamp_ms": timestamp_ms
                        })

                    # 7. Line Crossing logic
                    history = self.track_history.get(tracker_id, [])
                    if history:
                        prev_frame, prev_pt, prev_ts = history[-1]
                        
                        # Loop through drawn gates
                        for p in self.paths:
                            crossing_dir = self.crossing_detector.detect_crossing(
                                track_id=tracker_id,
                                prev_pt=prev_pt,
                                curr_pt=(cx, cy),
                                path_id=p["id"],
                                polyline_pts=p["coordinates"],
                                frame_no=frame_no
                            )
                            
                            if crossing_dir:
                                print(f"[CROSSING] Vehicle ID {tracker_id} ({class_name}) crossed path '{p['label']}' in direction {crossing_dir} at frame {frame_no}")
                                
                                # Add to DB batch
                                self.crossing_batch.append({
                                    "id": str(UUID(bytes=os.urandom(16))),
                                    "vehicle_id": str(vehicle_uuid),
                                    "path_id": str(p["id"]),
                                    "direction": crossing_dir,
                                    "frame_no": frame_no
                                })
                                
                                 # Increment local counts for HUD drawing
                                self.crossing_counts.setdefault(p["id"], {"A_TO_B": 0, "B_TO_A": 0})
                                self.crossing_counts[p["id"]][crossing_dir] += 1
                                
                                # Cache metric count in Redis
                                self._increment_redis_count(p["id"], crossing_dir, class_name)
                    
                    # Update local tracking history
                    self.track_history.setdefault(tracker_id, []).append((frame_no, (cx, cy), timestamp_ms))
                    
                    # Update inactive tracking state
                    self.inactive_tracks[tracker_id] = (frame_no, cx, cy, class_name)

                # 8. Visual overlay annotation & output video writing
                annotated_frame = frame.copy()
                
                # Draw polylines (gates)
                for p in self.paths:
                    coords = p["coordinates"]
                    if len(coords) >= 2:
                        pts = np.array([[int(pt["x"]), int(pt["y"])] for pt in coords], dtype=np.int32)
                        cv2.polylines(annotated_frame, [pts], isClosed=False, color=(255, 0, 255), thickness=3)
                        cv2.putText(annotated_frame, p["label"], (int(coords[0]["x"]), int(coords[0]["y"]) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                
                # Draw vehicle bounding boxes + labels with Supervision
                if len(tracked) > 0:
                    labels = []
                    for idx in range(len(tracked)):
                        t_id      = int(tracked.tracker_id[idx])
                        cls_id    = int(tracked.class_id[idx])
                        conf      = float(tracked.confidence[idx])
                        class_name = self.track_class_map.get(
                            t_id, self.default_classes.get(cls_id, "vehicle")
                        )
                        # Use sequential display ID instead of raw ByteTrack counter
                        disp_id = self._display_id_map.get(t_id, t_id)
                        labels.append(f"#{disp_id} {class_name} {conf:.2f}")
                    
                    annotated_frame = self.box_annotator.annotate(
                        scene=annotated_frame, detections=tracked, labels=labels
                    )
                
                # Draw the Traffic Crossing Counts HUD — sized proportionally to the frame
                num_paths = len(self.paths)
                if num_paths > 0:
                    # Scale to frame: keep panel to ≤ 1/3 of width and compact line height
                    hud_w  = min(190, width // 3)
                    line_h = 16
                    hud_h  = 28 + line_h * num_paths + 4
                    hud_x1 = width  - hud_w - 5
                    hud_y1 = 5
                    hud_x2 = width  - 5
                    hud_y2 = min(height - 4, hud_y1 + hud_h)

                    # Semi-transparent dark panel — blend only the panel ROI
                    overlay = annotated_frame.copy()
                    cv2.rectangle(overlay, (hud_x1, hud_y1), (hud_x2, hud_y2), (15, 15, 25), -1)
                    cv2.rectangle(overlay, (hud_x1, hud_y1), (hud_x2, hud_y2), (139, 92, 246), 1)
                    roi    = annotated_frame[hud_y1:hud_y2, hud_x1:hud_x2]
                    ov_roi = overlay[hud_y1:hud_y2, hud_x1:hud_x2]
                    # Guard against shape mismatch on unusual frame sizes
                    if roi.shape == ov_roi.shape and roi.size > 0:
                        annotated_frame[hud_y1:hud_y2, hud_x1:hud_x2] = cv2.addWeighted(
                            ov_roi, 0.75, roi, 0.25, 0
                        )

                    cv2.putText(annotated_frame, "Crossings", (hud_x1 + 5, hud_y1 + 13),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 170, 255), 1, cv2.LINE_AA)
                    cv2.line(annotated_frame,
                             (hud_x1 + 3, hud_y1 + 17), (hud_x2 - 3, hud_y1 + 17),
                             (80, 60, 130), 1)

                    for i, p in enumerate(self.paths):
                        p_id   = p["id"]
                        counts = self.crossing_counts.get(p_id, {"A_TO_B": 0, "B_TO_A": 0})
                        da     = (p.get("dir_a") or "A")[:8]
                        db_    = (p.get("dir_b") or "B")[:8]
                        txt    = f"{p['label']}: {da}={counts['A_TO_B']} {db_}={counts['B_TO_A']}"
                        y_pos  = hud_y1 + 28 + i * line_h
                        if y_pos < hud_y2 - 2:
                            cv2.putText(annotated_frame, txt, (hud_x1 + 5, y_pos),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 200), 1, cv2.LINE_AA)
                
                # Write the annotated frame and cache it for stride-gap filling
                video_writer.write(annotated_frame)
                last_annotated_frame = annotated_frame

                # Batch write execution
                if processed_frame_count % 30 == 0:
                    self._flush_batches()

                # Periodic progress polling updates
                if frame_no % 10 == 0:
                    self._update_progress(frame_no, total_frames)

            # Flush any remaining items in database batches
            self._flush_batches()
            self._update_progress(total_frames, total_frames, status="done")
            
            # Update video state in DB
            self.db.execute(
                text("UPDATE videos SET status = 'done', processed_at = :now WHERE id = :id"),
                {"now": datetime.utcnow(), "id": str(self.video_id)}
            )
            self.db.commit()

        except Exception as e:
            try:
                self.db.rollback()  # Clear aborted transaction status
                self._update_progress(frame_no, total_frames, status="failed")
                self.db.execute(
                    text("UPDATE videos SET status = 'failed' WHERE id = :id"),
                    {"id": str(self.video_id)}
                )
                self.db.commit()
            except Exception as db_err:
                print(f"[Pipeline Fail-Safe DB Exception] Failed to set status to failed: {db_err}")
            raise e
        finally:
            cap.release()
            # Explicitly release and null the writer before any file rename.
            # On Windows, cv2.VideoWriter holds an exclusive file lock even after
            # .release() returns — a short retry loop works around WinError 32.
            if 'video_writer' in locals() and video_writer is not None:
                video_writer.release()
                video_writer = None
                gc.collect()  # encourage GC to drop the OS handle immediately

            # Re-encode temp mp4v file to H.264 with ffmpeg for browser playback
            try:
                import subprocess, time as _time

                def _safe_replace(src: str, dst: str, retries: int = 8, delay: float = 0.5):
                    """os.replace with retry loop for Windows file-lock (WinError 32)."""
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
                            "-pix_fmt", "yuv420p",    # broad browser compatibility
                            "-crf", "23",             # quality (18-28 typical)
                            "-preset", "fast",        # speed vs compression
                            "-movflags", "+faststart", # moov atom at start for streaming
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
