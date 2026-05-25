import uuid
from sqlalchemy import (
    Column, String, Integer, Float, ForeignKey, DateTime, BigInteger, Enum as SQLEnum, UniqueConstraint, Boolean
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.core.database import Base

class Video(Base):
    __tablename__ = "videos"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename = Column(String(255), nullable=False)
    filepath = Column(String(512), nullable=False)
    status = Column(
        SQLEnum("pending", "processing", "done", "failed", name="processing_status"), 
        default="pending", 
        nullable=False
    )
    fps = Column(Float, nullable=True)
    duration_sec = Column(Float, nullable=True)
    frame_count = Column(Integer, nullable=True)
    uploaded_at = Column(DateTime(timezone=True), server_default=func.now())
    processed_at = Column(DateTime(timezone=True), nullable=True)
    
    # Custom Processing & Ingestion Settings
    is_live = Column(Boolean, default=False, nullable=False)
    model_size = Column(Integer, default=640, nullable=False)
    confidence_threshold = Column(Float, default=0.45, nullable=False)
    frame_skip = Column(Boolean, default=True, nullable=False)
    model_choice = Column(String(50), default="yolo11s", nullable=False)
    use_sahi = Column(Boolean, default=False, nullable=False)
    sahi_slice_size = Column(Integer, default=640, nullable=False)
    sahi_overlap_ratio = Column(Float, default=0.2, nullable=False)
    sahi_target_classes = Column(String(255), default="motorcycle,bicycle,pedestrian", nullable=False)
    sahi_frame_interval = Column(Integer, default=2, nullable=False)
    sahi_tiles_processed = Column(Integer, default=0, nullable=False)
    sahi_extra_detections = Column(Integer, default=0, nullable=False)
    avg_sahi_overhead_ms = Column(Float, default=0.0, nullable=False)

    paths = relationship("DrawnPath", back_populates="video", cascade="all, delete-orphan")
    vehicles = relationship("Vehicle", back_populates="video", cascade="all, delete-orphan")


class DrawnPath(Base):
    __tablename__ = "drawn_paths"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    video_id = Column(UUID(as_uuid=True), ForeignKey("videos.id", ondelete="CASCADE"), nullable=False)
    label = Column(String(100), nullable=False)
    coordinates = Column(JSONB, nullable=False)  # Array of {x, y}
    direction_a_label = Column(String(100), nullable=False)
    direction_b_label = Column(String(100), nullable=False)
    is_polygon = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    video = relationship("Video", back_populates="paths")
    crossings = relationship("PathCrossing", back_populates="path", cascade="all, delete-orphan")


class Vehicle(Base):
    __tablename__ = "vehicles"
    __table_args__ = (UniqueConstraint("video_id", "track_id", name="vehicles_video_id_track_id_key"),)

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    video_id = Column(UUID(as_uuid=True), ForeignKey("videos.id", ondelete="CASCADE"), nullable=False)
    track_id = Column(Integer, nullable=False)
    class_name = Column(String(50), nullable=False)
    confidence_avg = Column(Float, nullable=False)
    first_seen_frame = Column(Integer, nullable=False)
    last_seen_frame = Column(Integer, nullable=True)

    video = relationship("Video", back_populates="vehicles")
    trajectories = relationship("Trajectory", back_populates="vehicle", cascade="all, delete-orphan")
    crossings = relationship("PathCrossing", back_populates="vehicle", cascade="all, delete-orphan")
    flows = relationship(
        "PathFlow", 
        back_populates="vehicle", 
        cascade="all, delete-orphan",
        foreign_keys="[PathFlow.vehicle_id]"
    )


class Trajectory(Base):
    __tablename__ = "trajectories"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    vehicle_id = Column(UUID(as_uuid=True), ForeignKey("vehicles.id", ondelete="CASCADE"), nullable=False)
    frame_no = Column(Integer, nullable=False)
    cx = Column(Float, nullable=False)
    cy = Column(Float, nullable=False)
    timestamp_ms = Column(Integer, nullable=False)

    vehicle = relationship("Vehicle", back_populates="trajectories")


class PathCrossing(Base):
    __tablename__ = "path_crossings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    vehicle_id = Column(UUID(as_uuid=True), ForeignKey("vehicles.id", ondelete="CASCADE"), nullable=False)
    path_id = Column(UUID(as_uuid=True), ForeignKey("drawn_paths.id", ondelete="CASCADE"), nullable=False)
    direction = Column(SQLEnum("A_TO_B", "B_TO_A", name="crossing_direction"), nullable=False)
    frame_no = Column(Integer, nullable=False)
    crossed_at = Column(DateTime(timezone=True), server_default=func.now())

    vehicle = relationship("Vehicle", back_populates="crossings")
    path = relationship("DrawnPath", back_populates="crossings")


class PathFlow(Base):
    __tablename__ = "path_flow"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    vehicle_id = Column(UUID(as_uuid=True), ForeignKey("vehicles.id", ondelete="CASCADE"), nullable=False)
    from_path_id = Column(UUID(as_uuid=True), ForeignKey("drawn_paths.id", ondelete="SET NULL"), nullable=True)
    to_path_id = Column(UUID(as_uuid=True), ForeignKey("drawn_paths.id", ondelete="CASCADE"), nullable=False)
    crossed_at = Column(DateTime(timezone=True), server_default=func.now())

    vehicle = relationship("Vehicle", back_populates="flows")
    from_path = relationship("DrawnPath", foreign_keys=[from_path_id])
    to_path = relationship("DrawnPath", foreign_keys=[to_path_id])


class VehicleSpeed(Base):
    __tablename__ = "vehicle_speed"
    
    id = Column(UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid())
    vehicle_id = Column(UUID(as_uuid=True), ForeignKey("vehicles.id", ondelete="CASCADE"), nullable=False)
    feed_id = Column(String(255), nullable=False)
    frame_id = Column(BigInteger, nullable=False)
    timestamp_ms = Column(BigInteger, nullable=False)
    speed_kmh = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)
    pixel_per_meter = Column(Float, nullable=False)
    lane_id = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    vehicle = relationship("Vehicle")


class LaneQueueState(Base):
    __tablename__ = "lane_queue_state"
    
    id = Column(UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid())
    feed_id = Column(String(255), nullable=False)
    lane_id = Column(String(255), nullable=False)
    snapshot_ts = Column(DateTime(timezone=True), nullable=False)
    vehicle_count = Column(Integer, nullable=False)
    queue_length_m = Column(Float, nullable=False)
    queue_growth_rate = Column(Float, nullable=False)
    congestion_level = Column(String(50), nullable=False)  # LOW, MEDIUM, HIGH
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class TrafficForecast(Base):
    __tablename__ = "traffic_forecast"
    
    id = Column(UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid())
    feed_id = Column(String(255), nullable=False)
    lane_id = Column(String(255), nullable=False)
    generated_at = Column(DateTime(timezone=True), nullable=False)
    horizon_minutes = Column(Integer, nullable=False)  # 5, 15, 60
    predicted_count = Column(Integer, nullable=False)
    congestion_level = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    model_version = Column(String(100), default="exp_smooth_v1")
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class TrajectoryHeatmap(Base):
    __tablename__ = "trajectory_heatmap"
    
    id = Column(UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid())
    feed_id = Column(String(255), nullable=False)
    lane_id = Column(String(255), nullable=True)
    time_window_start = Column(DateTime(timezone=True), nullable=False)
    time_window_end = Column(DateTime(timezone=True), nullable=False)
    grid_rows = Column(Integer, nullable=False)
    grid_cols = Column(Integer, nullable=False)
    density_matrix = Column(JSONB, nullable=False)
    hotspot_coords = Column(JSONB, nullable=False)
    export_path = Column(String(512), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

