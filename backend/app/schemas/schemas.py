from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from uuid import UUID
from datetime import datetime

# Common Point coordinates
class Point(BaseModel):
    x: float
    y: float

# --- Video schemas ---
class VideoUploadResponse(BaseModel):
    video_id: UUID
    status: str
    filename: str

class VideoStatusResponse(BaseModel):
    status: str
    progress_pct: float
    current_frame: int
    total_frames: int

# --- Drawn Paths schemas ---
class PathCreate(BaseModel):
    label: str
    coordinates: List[Point] = Field(..., description="Ordered list of polyline nodes")
    dir_a: str = Field(..., description="Label for A to B flow")
    dir_b: str = Field(..., description="Label for B to A flow")
    is_polygon: Optional[bool] = Field(False, description="Flag indicating if the path is a closed polygon zone")

class SavePathsRequest(BaseModel):
    video_id: UUID
    paths: List[PathCreate]

class SavedPathResponse(BaseModel):
    id: UUID
    label: str

class SavePathsResponse(BaseModel):
    saved_paths: List[SavedPathResponse]

# --- Trajectory / Tracking schemas ---
class TrajectoryPoint(BaseModel):
    frame_no: int
    cx: float
    cy: float
    timestamp_ms: int

class VehicleTrackData(BaseModel):
    track_id: int
    class_name: str
    confidence_avg: float
    trajectory: List[TrajectoryPoint]

class TrackingDataResponse(BaseModel):
    video_id: UUID
    frame_start: int
    frame_end: int
    total_records: int
    vehicles: List[VehicleTrackData]

# --- Analytics & Counts schemas ---
class ClassBreakdown(BaseModel):
    class_name: str
    count: int          # total crossings
    a_to_b_count: int = 0
    b_to_a_count: int = 0

class PathStats(BaseModel):
    path_id: UUID
    label: str
    direction_a_label: str
    direction_b_label: str
    a_to_b_count: int
    b_to_a_count: int
    class_breakdown: List[ClassBreakdown]

class PathStatsResponse(BaseModel):
    video_id: UUID
    paths: List[PathStats]

class BusiestPath(BaseModel):
    path_id: UUID
    label: str
    total_count: int

class IntersectionCongestion(BaseModel):
    path_id: UUID
    label: str
    crossings_per_min: float
    level: str  # "green", "amber", "red"

class AnalyticsResponse(BaseModel):
    video_id: UUID
    total_vehicles: int
    class_breakdown: List[ClassBreakdown]
    congestion_scores: List[IntersectionCongestion]
    top_busiest_paths: List[BusiestPath]
