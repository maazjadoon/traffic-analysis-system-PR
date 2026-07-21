import os
import sys
import time
import json
import math
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any

import redis
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.models.models import VehicleSpeed, LaneQueueState, TrafficForecast, TrajectoryHeatmap

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='{"ts": "%(asctime)s", "module": "%(name)s", "level": "%(levelname)s", "msg": "%(message)s"}',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("OmniTrafficWorkers")

class ScaleEstimator:
    """Dynamically estimates pixel-to-meter ratio per lane by clustering vehicle box widths."""
    def __init__(self):
        # Maps lane_id -> list of vehicle bbox widths
        self.lane_bbox_history: Dict[str, List[float]] = {}
        self.default_scale = 15.0  # pixels per meter

    def record_width(self, lane_id: str, bbox_w: float):
        if not lane_id:
            return
        history = self.lane_bbox_history.setdefault(lane_id, [])
        history.append(bbox_w)
        # Keep only the last 150 detections for dynamic adaptation
        if len(history) > 150:
            history.pop(0)

    def get_scale(self, lane_id: str) -> Tuple[float, float]:
        """Returns (pixel_per_meter, confidence)"""
        if not lane_id or lane_id not in self.lane_bbox_history or len(self.lane_bbox_history[lane_id]) < 10:
            return self.default_scale, 0.2  # Fallback scale with low confidence
        
        widths = self.lane_bbox_history[lane_id]
        # Calculate median box width of cars to avoid outliers
        sorted_widths = sorted(widths)
        median_w = sorted_widths[len(sorted_widths) // 2]
        
        # Standard passenger car width is ~1.8 meters
        scale = median_w / 1.8
        
        # Confidence increases with sample size (up to 1.0 at 50+ samples)
        confidence = min(1.0, len(widths) / 50.0)
        
        # Ensure scale is within realistic boundaries (e.g. 5.0 to 100.0 pixels per meter)
        if scale < 5.0 or scale > 100.0:
            return self.default_scale, 0.2
            
        return float(scale), float(confidence)


class KalmanFilter1D:
    """Simple 1D Kalman filter to smooth velocity measurements and reduce coordinate noise."""
    def __init__(self, process_variance: float = 1.0, measurement_variance: float = 8.0):
        self.q = process_variance
        self.r = measurement_variance
        self.x = 0.0  # Estimated speed state
        self.p = 10.0  # State estimation error covariance
        self.initialized = False

    def update(self, measurement: float) -> float:
        if not self.initialized:
            self.x = measurement
            self.p = 10.0
            self.initialized = True
            return self.x

        # Prediction
        x_pred = self.x
        p_pred = self.p + self.q

        # Kalman Gain
        k = p_pred / (p_pred + self.r)

        # Update
        self.x = x_pred + k * (measurement - x_pred)
        self.p = (1.0 - k) * p_pred
        return self.x


class OmniTrafficIntelligenceEngine:
    def __init__(self):
        self.redis_client = redis.from_url(settings.REDIS_URL, protocol=2)
        self.sync_engine = create_engine(settings.SYNC_DATABASE_URL, pool_pre_ping=True)
        self.Session = sessionmaker(autocommit=False, autoflush=False, bind=self.sync_engine)
        
        # Track historical states for calculations
        # speed tracking: (feed_id, vehicle_id) -> list of (timestamp_ms, cx, cy)
        self.vehicle_histories: Dict[Tuple[str, str], List[Tuple[int, float, float]]] = {}
        self.scale_estimator = ScaleEstimator()
        
        # Kalman filters for speed smoothing: (feed_id, vehicle_id) -> KalmanFilter1D
        self.kalman_filters: Dict[Tuple[str, str], KalmanFilter1D] = {}
        
        # Store latest estimated speed: (feed_id, vehicle_id) -> speed_kmh
        self.latest_speeds: Dict[Tuple[str, str], float] = {}
        
        # Keep track of active vehicle locations: feed_id -> set of active vehicles
        self.active_vehicles: Dict[str, Dict[str, Dict[str, Any]]] = {}

        # Queue tracking metrics
        # (feed_id, lane_id) -> last snapshot counts
        self.queue_histories: Dict[Tuple[str, str], List[Tuple[datetime, int]]] = {}

    def parse_event(self, raw_msg: dict) -> dict:
        """Helper to decode Redis Stream message fields safely."""
        return {k.decode(): v.decode() for k, v in raw_msg.items()}

    def run_speed_and_queue_pipeline(self):
        """
        Consumes high-frequency events from trajectory_events stream,
        calculates speeds using Kalman filter, and computes lane queues.
        """
        logger.info("Initializing high-frequency Speed & Queue Consumer Loop...")
        
        # Setup consumer group for load balancing and persistent offset tracking
        stream_name = "trajectory_events"
        group_name = "intelligence_group"
        consumer_name = f"consumer_{os.getpid()}"
        
        try:
            self.redis_client.xgroup_create(stream_name, group_name, id="0", mkstream=True)
            logger.info(f"Created Redis Streams Consumer Group: {group_name}")
        except redis.exceptions.ResponseError as err:
            if "already exists" in str(err).lower():
                logger.info(f"Redis Streams Consumer Group '{group_name}' already exists.")
            else:
                raise err

        last_queue_time = time.time()
        
        while True:
            try:
                # Read batch of trajectory events (wait up to 500ms)
                streams = self.redis_client.xreadgroup(
                    groupname=group_name,
                    consumername=consumer_name,
                    streams={stream_name: ">"},
                    count=100,
                    block=500
                )
                
                if not streams:
                    # Execute periodic queue state snapshots even when stream is quiet
                    if time.time() - last_queue_time >= 2.0:
                        self.process_queue_snapshots()
                        last_queue_time = time.time()
                    continue

                db_session = self.Session()
                speed_inserts = []
                
                for _, messages in streams:
                    for msg_id, raw_msg in messages:
                        event = self.parse_event(raw_msg)
                        
                        feed_id = event.get("feed_id")
                        vehicle_id = event.get("vehicle_id")
                        frame_id = int(event.get("frame_id", 0))
                        timestamp_ms = int(event.get("timestamp_ms", 0))
                        cx = float(event.get("x", 0.0))
                        cy = float(event.get("y", 0.0))
                        bbox_w = float(event.get("bbox_w", 0.0))
                        bbox_h = float(event.get("bbox_h", 0.0))
                        lane_id = event.get("lane_id")
                        vehicle_class = event.get("vehicle_class", "car")
                        
                        # Dynamic Scale Calibration Ingestion
                        if vehicle_class == "car" and lane_id:
                            self.scale_estimator.record_width(lane_id, bbox_w)
                            
                        # Speed estimation
                        speed_val, confidence, scale_used = self.estimate_vehicle_speed(
                            feed_id=feed_id,
                            vehicle_id=vehicle_id,
                            timestamp_ms=timestamp_ms,
                            cx=cx,
                            cy=cy,
                            lane_id=lane_id
                        )
                        
                        # Store in active map for Queue Worker checks
                        feed_active = self.active_vehicles.setdefault(feed_id, {})
                        feed_active[vehicle_id] = {
                            "lane_id": lane_id,
                            "speed": speed_val,
                            "cx": cx,
                            "cy": cy,
                            "class": vehicle_class,
                            "last_seen": time.time()
                        }
                        
                        # Store speed estimation batch insert
                        # Find vehicle primary key UUID from DB using unique constraint
                        v_uuid = db_session.execute(
                            text("SELECT id FROM vehicles WHERE video_id = :vid AND track_id = :tid"),
                            {"vid": feed_id, "tid": int(vehicle_id)}
                        ).scalar()
                        
                        if v_uuid:
                            speed_inserts.append({
                                "vehicle_id": str(v_uuid),
                                "feed_id": feed_id,
                                "frame_id": frame_id,
                                "timestamp_ms": timestamp_ms,
                                "speed_kmh": float(round(speed_val, 2)),
                                "confidence": float(round(confidence, 2)),
                                "pixel_per_meter": float(round(scale_used, 3)),
                                "lane_id": lane_id or None
                            })
                            
                        # Acknowledge processed stream event
                        self.redis_client.xack(stream_name, group_name, msg_id)
                        
                # Bulk DB write speeds
                if speed_inserts:
                    try:
                        db_session.execute(
                            text("""
                                INSERT INTO vehicle_speed (vehicle_id, feed_id, frame_id, timestamp_ms, speed_kmh, confidence, pixel_per_meter, lane_id)
                                VALUES (:vehicle_id, :feed_id, :frame_id, :timestamp_ms, :speed_kmh, :confidence, :pixel_per_meter, :lane_id)
                            """),
                            speed_inserts
                        )
                        db_session.commit()
                        
                        # Ephemeral updates to Redis Streams for live UI feeds
                        for item in speed_inserts:
                            self.redis_client.xadd(
                                "intelligence_events",
                                {
                                    "type": "speed_update",
                                    "feed_id": item["feed_id"],
                                    "vehicle_id": item["vehicle_id"],
                                    "speed_kmh": str(item["speed_kmh"]),
                                    "confidence": str(item["confidence"]),
                                    "lane_id": item["lane_id"] or ""
                                },
                                maxlen=2000,
                                approximate=True
                            )
                    except Exception as db_err:
                        db_session.rollback()
                        logger.error(f"[Safeguard Log] Bulk vehicle_speed insert failed: {db_err}. Full Payload: {json.dumps(speed_inserts, default=str)}")
                        
                        # Safe single-row fallback retry mechanism so valid events are preserved
                        logger.info("Attempting single-row fallback insert recovery...")
                        for record in speed_inserts:
                            try:
                                db_session.execute(
                                    text("""
                                        INSERT INTO vehicle_speed (vehicle_id, feed_id, frame_id, timestamp_ms, speed_kmh, confidence, pixel_per_meter, lane_id)
                                        VALUES (:vehicle_id, :feed_id, :frame_id, :timestamp_ms, :speed_kmh, :confidence, :pixel_per_meter, :lane_id)
                                    """),
                                    record
                                )
                                db_session.commit()
                            except Exception as single_err:
                                db_session.rollback()
                                logger.error(f"[Safeguard Recovery Error] Failed to recover single speed record: {single_err}. Record: {record}")
                db_session.close()

                # Process queues every 2.0s
                if time.time() - last_queue_time >= 2.0:
                    self.process_queue_snapshots()
                    last_queue_time = time.time()
                    
            except Exception as loop_err:
                logger.error(f"Exception inside trajectory stream consumer loop: {loop_err}")
                time.sleep(1.0)

    def estimate_vehicle_speed(
        self, feed_id: str, vehicle_id: str, timestamp_ms: int, cx: float, cy: float, lane_id: str
    ) -> Tuple[float, float, float]:
        """Calculates instantaneous smoothed velocity using Kalman noise filtering."""
        key = (feed_id, vehicle_id)
        history = self.vehicle_histories.setdefault(key, [])
        history.append((timestamp_ms, cx, cy))
        
        # Limit history size to prevent memory leaks
        if len(history) > 20:
            history.pop(0)
            
        scale, scale_conf = self.scale_estimator.get_scale(lane_id)
        
        if len(history) < 2:
            return 0.0, 0.1, scale
            
        prev_ts, prev_cx, prev_cy = history[-2]
        delta_t = (timestamp_ms - prev_ts) / 1000.0
        
        if delta_t <= 0.0:
            # Duplicate or out of order packet
            last_speed = self.latest_speeds.get(key, 0.0)
            return last_speed, 0.2, scale
            
        # Euclidean pixel displacement
        displacement_px = np_hypot = math.sqrt((cx - prev_cx)**2 + (cy - prev_cy)**2)
        displacement_m = displacement_px / scale
        
        # Raw speed in km/h
        raw_speed = (displacement_m / delta_t) * 3.6
        
        # Sanity check: cap extreme high speeds (e.g. over 180 km/h) due to coordinate noise
        if raw_speed > 180.0:
            raw_speed = 180.0
            
        # Kalman filter smoothing
        kf = self.kalman_filters.setdefault(key, KalmanFilter1D(process_variance=0.8, measurement_variance=6.0))
        smoothed_speed = kf.update(raw_speed)
        
        self.latest_speeds[key] = smoothed_speed
        
        # Calculate confidence base
        # Confidence increases as track length grows and matches high scale confidence
        track_length_multiplier = min(1.0, len(history) / 10.0)
        overall_confidence = scale_conf * track_length_multiplier
        
        return smoothed_speed, overall_confidence, scale

    def process_queue_snapshots(self):
        """Analyzes active vehicle clusters, identifies stationary vehicles, and logs queue lengths."""
        # Cleanup stale active vehicles (> 10s since last event)
        now = time.time()
        for feed_id, vehicles in list(self.active_vehicles.items()):
            stale_ids = [vid for vid, vdata in vehicles.items() if now - vdata["last_seen"] > 10.0]
            for vid in stale_ids:
                vehicles.pop(vid, None)
                key = (feed_id, vid)
                self.vehicle_histories.pop(key, None)
                self.kalman_filters.pop(key, None)
                self.latest_speeds.pop(key, None)
                
        # Group active vehicles by feed + lane
        # (feed_id, lane_id) -> list of vehicle data
        groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for feed_id, vehicles in self.active_vehicles.items():
            for vid, vdata in vehicles.items():
                lane_id = vdata["lane_id"]
                if lane_id:
                    groups.setdefault((feed_id, lane_id), []).append(vdata)

        db_session = self.Session()
        queue_inserts = []
        
        # Iterate over all registered drawn polygon paths inside Postgres to guarantee reporting
        db_lanes = db_session.execute(
            text("SELECT video_id, id, label FROM drawn_paths WHERE is_polygon = TRUE")
        ).fetchall()
        
        for feed_str, lane_uuid, label in db_lanes:
            feed_id = str(feed_str)
            lane_id = str(lane_uuid)
            
            lane_vehicles = groups.get((feed_id, lane_id), [])
            vehicle_count = len(lane_vehicles)
            
            # Stationary criteria: speed < 5 km/h
            stationary_vehicles = [v for v in lane_vehicles if v["speed"] < 5.0]
            stationary_count = len(stationary_vehicles)
            
            # Compute queue growth rate (change compared to snapshot 20s ago)
            history_key = (feed_id, lane_id)
            hist = self.queue_histories.setdefault(history_key, [])
            snapshot_time = datetime.now()
            hist.append((snapshot_time, stationary_count))
            
            # Keep history to 2 minutes
            while len(hist) > 60:
                hist.pop(0)
                
            growth_rate = 0.0
            if len(hist) > 10:
                # Compare current with 20 seconds ago (10 snapshots ago)
                prev_time, prev_count = hist[-10]
                dt_min = (snapshot_time - prev_time).total_seconds() / 60.0
                if dt_min > 0.0:
                    growth_rate = (stationary_count - prev_count) / dt_min
                    
            # Compute queue length in meters
            # Average regional vehicle length (5m) plus 2m safe gap
            scale, _ = self.scale_estimator.get_scale(lane_id)
            if stationary_count > 0:
                # Simple count-based physical spacing
                queue_length_m = stationary_count * 7.0
            else:
                queue_length_m = 0.0
                
            # Congestion grades: LOW, MEDIUM, HIGH
            congestion_level = "LOW"
            if stationary_count >= 8:
                congestion_level = "HIGH"
            elif stationary_count >= 3:
                congestion_level = "MEDIUM"
                
            queue_inserts.append({
                "feed_id": feed_id,
                "lane_id": lane_id,
                "snapshot_ts": snapshot_time,
                "vehicle_count": vehicle_count,
                "queue_length_m": float(round(queue_length_m, 2)),
                "queue_growth_rate": float(round(growth_rate, 2)),
                "congestion_level": congestion_level
            })
            
        if queue_inserts:
            try:
                db_session.execute(
                    text("""
                        INSERT INTO lane_queue_state (feed_id, lane_id, snapshot_ts, vehicle_count, queue_length_m, queue_growth_rate, congestion_level)
                        VALUES (:feed_id, :lane_id, :snapshot_ts, :vehicle_count, :queue_length_m, :queue_growth_rate, :congestion_level)
                    """),
                    queue_inserts
                )
                db_session.commit()
                
                # Push updates to Redis stream for WebSockets
                for q in queue_inserts:
                    self.redis_client.xadd(
                        "intelligence_events",
                        {
                            "type": "queue_update",
                            "feed_id": q["feed_id"],
                            "lane_id": q["lane_id"],
                            "snapshot_ts": q["snapshot_ts"].isoformat(),
                            "vehicle_count": str(q["vehicle_count"]),
                            "queue_length_m": str(q["queue_length_m"]),
                            "queue_growth_rate": str(q["queue_growth_rate"]),
                            "congestion_level": q["congestion_level"]
                        },
                        maxlen=2000,
                        approximate=True
                    )
            except Exception as err:
                db_session.rollback()
                logger.error(f"Failed to batch insert queue state: {err}")
                
        db_session.close()

    def run_forecasting_loop(self):
        """Runs the Exponential Smoothing Traffic Forecasting Worker every 5 minutes."""
        logger.info("Initializing 5-Minute Traffic Forecasting Loop...")
        
        while True:
            try:
                # Sleep at beginning of loop (runs every 5 minutes)
                time.sleep(300)
                
                logger.info("[Forecast Worker] Starting dynamic smoothing prediction cycle...")
                db_session = self.Session()
                
                # Query all active polygons
                lanes = db_session.execute(
                    text("SELECT id, video_id FROM drawn_paths WHERE is_polygon = TRUE")
                ).fetchall()
                
                for lane_uuid, feed_uuid in lanes:
                    lane_id = str(lane_uuid)
                    feed_id = str(feed_uuid)
                    
                    # Fetch last 2 hours of counts in 5-min buckets
                    history_query = text("""
                        SELECT date_trunc('minute', snapshot_ts - interval '1 minute' * (extract(minute from snapshot_ts)::int % 5)) as bucket,
                               avg(vehicle_count) as avg_count
                        FROM lane_queue_state
                        WHERE lane_id = :lane_id AND snapshot_ts >= :since
                        GROUP BY bucket
                        ORDER BY bucket DESC
                        LIMIT 24
                    """)
                    
                    since_time = datetime.now() - timedelta(hours=2)
                    rows = db_session.execute(
                        history_query,
                        {"lane_id": lane_id, "since": since_time}
                    ).fetchall()
                    
                    if len(rows) < 3:
                        # Cold start: insufficient history to perform robust forecast smoothing
                        # Generate static safe fallbacks
                        logger.warning(f"Insufficient history for forecasting on lane {lane_id}. Writing warm fallback state.")
                        forecast_inserts = [
                            {"feed_id": feed_id, "lane_id": lane_id, "generated_at": datetime.now(), "horizon_minutes": 5, "predicted_count": 4, "congestion_level": "LOW", "confidence": 0.15},
                            {"feed_id": feed_id, "lane_id": lane_id, "generated_at": datetime.now(), "horizon_minutes": 15, "predicted_count": 4, "congestion_level": "LOW", "confidence": 0.12},
                            {"feed_id": feed_id, "lane_id": lane_id, "generated_at": datetime.now(), "horizon_minutes": 60, "predicted_count": 5, "congestion_level": "LOW", "confidence": 0.10}
                        ]
                    else:
                        # Extract counts (reverse to chronological order)
                        counts = [float(r[1]) for r in reversed(rows)]
                        
                        # Apply Simple Exponential Smoothing (SES) in pure Python
                        # y_t = alpha * x_t + (1 - alpha) * y_t-1
                        alpha = 0.4
                        smoothed = [counts[0]]
                        for val in counts[1:]:
                            next_val = alpha * val + (1.0 - alpha) * smoothed[-1]
                            smoothed.append(next_val)
                            
                        base_prediction = smoothed[-1]
                        
                        # Forecast horizons: 5-min (1 step), 15-min (3 steps), 60-min (12 steps)
                        # We apply mild decay on horizons with confidence decay
                        f_5 = int(round(max(0.0, base_prediction)))
                        f_15 = int(round(max(0.0, base_prediction * 0.95)))
                        f_60 = int(round(max(0.0, base_prediction * 0.85)))
                        
                        def get_level(c):
                            if c >= 15: return "HIGH"
                            if c >= 5: return "MEDIUM"
                            return "LOW"
                            
                        forecast_inserts = [
                            {"feed_id": feed_id, "lane_id": lane_id, "generated_at": datetime.now(), "horizon_minutes": 5, "predicted_count": f_5, "congestion_level": get_level(f_5), "confidence": 0.75},
                            {"feed_id": feed_id, "lane_id": lane_id, "generated_at": datetime.now(), "horizon_minutes": 15, "predicted_count": f_15, "congestion_level": get_level(f_15), "confidence": 0.65},
                            {"feed_id": feed_id, "lane_id": lane_id, "generated_at": datetime.now(), "horizon_minutes": 60, "predicted_count": f_60, "congestion_level": get_level(f_60), "confidence": 0.45}
                        ]
                        
                    for f in forecast_inserts:
                        db_session.execute(
                            text("""
                                INSERT INTO traffic_forecast (feed_id, lane_id, generated_at, horizon_minutes, predicted_count, congestion_level, confidence)
                                VALUES (:feed_id, :lane_id, :generated_at, :horizon_minutes, :predicted_count, :congestion_level, :confidence)
                            """),
                            f
                        )
                    db_session.commit()
                    logger.info(f"[Forecast Worker SUCCESS] Finished forecast calculations for lane {lane_id}")
                    
                db_session.close()
            except Exception as forecast_err:
                logger.error(f"Forecast loop failure: {forecast_err}")
                time.sleep(30)

    def run_heatmap_loop(self):
        """Generates spatiotemporal 2D density heatmaps every 30 seconds."""
        logger.info("Initializing 30-Second Spatial Heatmap Density Loop...")
        
        while True:
            try:
                time.sleep(30)
                
                db_session = self.Session()
                
                # Fetch distinct videos processed in last 2 hours
                videos = db_session.execute(
                    text("SELECT id FROM videos WHERE status = 'done' OR is_live = TRUE")
                ).fetchall()
                
                for vid in videos:
                    feed_id = str(vid[0])
                    
                    # Fetch all trajectories over the last 30 minutes
                    traj_query = text("""
                        SELECT t.cx, t.cy, dp.id
                        FROM trajectories t
                        JOIN vehicles v ON t.vehicle_id = v.id
                        LEFT JOIN drawn_paths dp ON dp.video_id = v.video_id AND dp.is_polygon = TRUE
                        WHERE v.video_id = :feed_id AND t.frame_no >= (
                            SELECT COALESCE(max(frame_no), 0) - 1800 FROM trajectories tx
                            JOIN vehicles vx ON tx.vehicle_id = vx.id
                            WHERE vx.video_id = :feed_id
                        )
                    """)
                    
                    rows = db_session.execute(traj_query, {"feed_id": feed_id}).fetchall()
                    if not rows:
                        continue
                        
                    # Group coordinates by lane
                    lane_coords: Dict[str, List[Tuple[float, float]]] = {}
                    global_coords = []
                    
                    for r in rows:
                        cx, cy, lane_uuid = float(r[0]), float(r[1]), r[2]
                        global_coords.append((cx, cy))
                        if lane_uuid:
                            lane_coords.setdefault(str(lane_uuid), []).append((cx, cy))
                            
                    # Process matrix grids (20x20 rows/cols)
                    grid_sz = 20
                    
                    # Helper to map points to density matrix
                    def build_matrix(coords: List[Tuple[float, float]]) -> Tuple[List[List[float]], List[Dict[str, Any]]]:
                        matrix = [[0.0] * grid_sz for _ in range(grid_sz)]
                        if not coords:
                            return matrix, []
                            
                        # Bounding box of coordinates to scale grid relatively
                        xs = [c[0] for c in coords]
                        ys = [c[1] for c in coords]
                        
                        xmin, xmax = min(xs), max(xs)
                        ymin, ymax = min(ys), max(ys)
                        
                        x_span = max(1.0, xmax - xmin)
                        y_span = max(1.0, ymax - ymin)
                        
                        for x, y in coords:
                            col = min(grid_sz - 1, int(((x - xmin) / x_span) * grid_sz))
                            row = min(grid_sz - 1, int(((y - ymin) / y_span) * grid_sz))
                            matrix[row][col] += 1.0
                            
                        # Normalize grid matrix
                        max_val = max(1.0, max(max(r) for r in matrix))
                        normalized = [[round(val / max_val, 3) for val in row] for row in matrix]
                        
                        # Extract hotspots (density >= 0.75)
                        hotspots = []
                        for r_idx in range(grid_sz):
                            for c_idx in range(grid_sz):
                                val = normalized[r_idx][c_idx]
                                if val >= 0.75:
                                    # Map coordinates back to frame pixel space
                                    px_x = xmin + (c_idx / grid_sz) * x_span
                                    px_y = ymin + (r_idx / grid_sz) * y_span
                                    hotspots.append({
                                        "x": float(round(px_x, 2)),
                                        "y": float(round(px_y, 2)),
                                        "intensity": float(val),
                                        "hotspot_type": "congestion"
                                    })
                        return normalized, hotspots
                        
                    # 1. Save global heatmap
                    density, spots = build_matrix(global_coords)
                    time_start = datetime.now() - timedelta(minutes=30)
                    time_end = datetime.now()
                    
                    db_session.execute(
                        text("""
                            INSERT INTO trajectory_heatmap (feed_id, lane_id, time_window_start, time_window_end, grid_rows, grid_cols, density_matrix, hotspot_coords)
                            VALUES (:feed_id, NULL, :start, :end, 20, 20, CAST(:density AS jsonb), CAST(:hotspots AS jsonb))
                        """),
                        {
                            "feed_id": feed_id,
                            "start": time_start,
                            "end": time_end,
                            "density": json.dumps(density),
                            "hotspots": json.dumps(spots)
                        }
                    )
                    
                    # 2. Save individual lane heatmaps
                    for lane_id, coords in lane_coords.items():
                        lane_density, lane_spots = build_matrix(coords)
                        db_session.execute(
                            text("""
                                INSERT INTO trajectory_heatmap (feed_id, lane_id, time_window_start, time_window_end, grid_rows, grid_cols, density_matrix, hotspot_coords)
                                VALUES (:feed_id, :lane_id, :start, :end, 20, 20, CAST(:density AS jsonb), CAST(:hotspots AS jsonb))
                            """),
                            {
                                "feed_id": feed_id,
                                "lane_id": lane_id,
                                "start": time_start,
                                "end": time_end,
                                "density": json.dumps(lane_density),
                                "hotspots": json.dumps(lane_spots)
                            }
                        )
                    db_session.commit()
                    logger.info(f"[Heatmap Worker SUCCESS] Reconstructed heatmaps for feed {feed_id}")
                    
                db_session.close()
            except Exception as heatmap_err:
                logger.error(f"Heatmap calculations error: {heatmap_err}")
                time.sleep(10)


def start_all_background_workers():
    """Main bootstrapper executing all 4 modular workers inside distinct background threads."""
    engine = OmniTrafficIntelligenceEngine()
    
    import threading
    
    threads = [
        threading.Thread(target=engine.run_speed_and_queue_pipeline, name="SpeedQueueWorker", daemon=True),
        threading.Thread(target=engine.run_forecasting_loop, name="TrafficForecastWorker", daemon=True),
        threading.Thread(target=engine.run_heatmap_loop, name="TrajectoryHeatmapWorker", daemon=True)
    ]
    
    logger.info("OmniTraffic v2 Bootstrap: Launching intelligence background workers...")
    for t in threads:
        t.start()
        logger.info(f"Successfully launched background thread: {t.name}")
        
    return engine
