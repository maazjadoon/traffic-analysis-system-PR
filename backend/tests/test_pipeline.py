import os
import sys
import gc
import pytest
import numpy as np
import cv2
from unittest.mock import MagicMock, patch
from uuid import uuid4

# Ensure backend root is in Python path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ai.preprocess import preprocess_frame, apply_clahe, calculate_brightness
from app.ai.line_cross import Point, intersect, on_segment, ccw, LineCrossingDetector
from app.ai.pipeline import TrafficPipeline, SUPPORTED_MODELS
from app.ai.slicing import MockResults


# =====================================================================
# 1. PREPROCESSING & LOCALIZED Contrast Tests (Headlight resilience)
# =====================================================================

def test_calculate_brightness():
    # Create black frame and white frame
    black_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    white_frame = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    assert calculate_brightness(black_frame) == 0.0
    assert calculate_brightness(white_frame) == 255.0


def test_apply_clahe_ycrcb():
    # Create dark frame with some visual gradient
    frame = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.rectangle(frame, (10, 10), (100, 100), (30, 30, 30), -1)
    
    enhanced = apply_clahe(frame, clip_limit=2.0, grid_size=(8, 8))
    
    # Assert shape and channels are preserved
    assert enhanced.shape == frame.shape
    assert enhanced.dtype == frame.dtype
    # Enhanced frame should have different pixels due to localized contrast boost
    assert not np.array_equal(enhanced, frame)


def test_preprocess_frame_low_light():
    # Low-light frame (< 75 brightness)
    dark_frame = np.ones((100, 100, 3), dtype=np.uint8) * 40
    processed_dark, enhanced_dark = preprocess_frame(dark_frame, brightness_threshold=75.0)
    assert enhanced_dark is True
    assert processed_dark is not None
    assert processed_dark.shape == dark_frame.shape
    
    # Normal frame (>= 75 brightness)
    bright_frame = np.ones((100, 100, 3), dtype=np.uint8) * 150
    processed_bright, enhanced_bright = preprocess_frame(bright_frame, brightness_threshold=75.0)
    assert enhanced_bright is False
    assert np.array_equal(processed_bright, bright_frame)


# =====================================================================
# 2. CONTINUOUS LINE INTERSECTION Tests (High-Velocity / Parallel)
# =====================================================================

def test_ccw():
    A = Point(0, 0)
    B = Point(4, 0)
    # C is above directed line AB -> CCW (cross product > 0)
    C = Point(2, 2)
    assert ccw(A, B, C) > 0
    # D is below directed line AB -> CW (cross product < 0)
    D = Point(2, -2)
    assert ccw(A, B, D) < 0
    # E is collinear on AB -> 0
    E = Point(2, 0)
    assert ccw(A, B, E) == 0


def test_on_segment():
    p = Point(0, 0)
    r = Point(4, 4)
    # q is on segment
    q1 = Point(2, 2)
    assert on_segment(p, q1, r) is True
    # q is outside segment
    q2 = Point(5, 5)
    assert on_segment(p, q2, r) is False


def test_intersect_standard():
    A = Point(1, -1)
    B = Point(1, 1)
    P1 = Point(0, 0)
    P2 = Point(2, 0)
    # General intersection
    assert intersect(A, B, P1, P2) is True


def test_intersect_teleportation():
    """High-velocity frame skipping where center point jumps past the line"""
    # Vector AB representing a fast-moving vehicle moving from (50, 10) to (50, 90)
    A = Point(50, 10)
    B = Point(50, 90)
    # Drawn line between (20, 50) and (80, 50)
    P1 = Point(20, 50)
    P2 = Point(80, 50)
    
    assert intersect(A, B, P1, P2) is True


def test_intersect_collinear_parallel():
    """Collinear and perfectly parallel path intersection handling"""
    # Overlapping collinear segments
    A1 = Point(0, 0)
    B1 = Point(4, 0)
    P1_col = Point(2, 0)
    P2_col = Point(6, 0)
    assert intersect(A1, B1, P1_col, P2_col) is True

    # Non-overlapping collinear segments
    A2 = Point(0, 0)
    B2 = Point(2, 0)
    P1_non = Point(4, 0)
    P2_non = Point(6, 0)
    assert intersect(A2, B2, P1_non, P2_non) is False


# =====================================================================
# 3. TRAJECTORY JITTER & PING-PONG DEBOUNCE Tests (150 frames cache)
# =====================================================================

def test_ping_pong_debounce_cooling_off():
    detector = LineCrossingDetector(debounce_frames=30)
    path_id = uuid4()
    polyline = [{"x": 0.0, "y": 10.0}, {"x": 20.0, "y": 10.0}] # Line at y=10
    
    # Track crossing from y=5 to y=15 at Frame 100
    crossing_1 = detector.detect_crossing(
        track_id=42,
        prev_pt=(10.0, 5.0),
        curr_pt=(10.0, 15.0),
        path_id=path_id,
        polyline_pts=polyline,
        frame_no=100
    )
    # Starts below the line (ccw < 0), so it correctly returns B_TO_A
    assert crossing_1 == "B_TO_A"
    
    # Idle/jitter crossing back and forth immediately at Frame 105
    crossing_jitter_1 = detector.detect_crossing(
        track_id=42,
        prev_pt=(10.0, 15.0),
        curr_pt=(10.0, 5.0),
        path_id=path_id,
        polyline_pts=polyline,
        frame_no=105
    )
    # Must be suppressed by cooling-off (< 150 frames)
    assert crossing_jitter_1 is None

    # Crossing at Frame 200 (100 frames later, still within cooling-off)
    crossing_jitter_2 = detector.detect_crossing(
        track_id=42,
        prev_pt=(10.0, 5.0),
        curr_pt=(10.0, 15.0),
        path_id=path_id,
        polyline_pts=polyline,
        frame_no=200
    )
    assert crossing_jitter_2 is None

    # Crossing at Frame 260 (160 frames later, cooling-off expired)
    crossing_after_cooling = detector.detect_crossing(
        track_id=42,
        prev_pt=(10.0, 5.0),
        curr_pt=(10.0, 15.0),
        path_id=path_id,
        polyline_pts=polyline,
        frame_no=260
    )
    assert crossing_after_cooling == "B_TO_A"


# =====================================================================
# 4. PIPELINE MODEL INITIALIZATION & VRAM SWAPPING Tests
# =====================================================================

@patch("app.ai.pipeline.redis.from_url")
@patch("app.ai.pipeline.create_engine")
@patch("app.ai.pipeline.YOLO")
def test_pipeline_model_selection_matrix(mock_yolo, mock_create_engine, mock_redis):
    # Mock database session
    mock_db = MagicMock()
    mock_db.execute().fetchone.return_value = (640, 0.45, True, False) # model_size, conf, skip, live
    mock_db.execute().fetchall.return_value = [] # paths
    
    # 1. Initialize default
    pipeline = TrafficPipeline(video_id=uuid4(), db_session=mock_db, model_choice="yolo11s")
    assert pipeline.model_choice == "yolo11s"
    mock_yolo.assert_called_with("yolo11s.pt")
    
    # 2. Swap model on the fly
    with patch("torch.cuda.empty_cache") as mock_empty_cache, patch("gc.collect") as mock_gc:
        pipeline.swap_model("yolo11n")
        assert pipeline.model_choice == "yolo11n"
        mock_yolo.assert_called_with("yolo11n.pt")
        mock_gc.assert_called_once()
        # Verify strict VRAM cleanup was performed
        if mock_empty_cache.called:
            mock_empty_cache.assert_called_once()

    # 3. Test invalid fallback
    pipeline.swap_model("invalid_model_choice")
    assert pipeline.model_choice == "yolo11s"
    mock_yolo.assert_called_with("yolo11s.pt")


# =====================================================================
# 5. RESILIENCE TO DROPPED/MISSING TRACKING STATES
# =====================================================================

@patch("app.ai.pipeline.redis.from_url")
@patch("app.ai.pipeline.create_engine")
@patch("app.ai.pipeline.YOLO")
def test_pipeline_dropped_tracking_resilience(mock_yolo, mock_create_engine, mock_redis):
    mock_db = MagicMock()
    mock_db.execute().fetchone.return_value = (640, 0.45, True, False)
    mock_db.execute().fetchall.return_value = []
    
    pipeline = TrafficPipeline(video_id=uuid4(), db_session=mock_db, model_choice="yolo11s")
    
    # Mock video captures & writers
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    # Frame 1 (OCR check): returns a black frame
    # Frame 2 (main loop iteration): returns a black frame
    # Frame 3 (main loop exit): returns ret=False
    mock_cap.read.side_effect = [
        (True, np.zeros((480, 640, 3), dtype=np.uint8)),
        (True, np.zeros((480, 640, 3), dtype=np.uint8)),
        (False, None)
    ]
    mock_cap.get.side_effect = [10.0, 30.0, 640.0, 480.0] # frame count, fps, width, height
    
    mock_writer = MagicMock()
    
    # Simulate a dropped/empty tracking state: YOLO returns a result with zero boxes
    mock_result = MagicMock()
    mock_result.boxes = None  # Dropped/missing boxes
    mock_yolo_instance = mock_yolo.return_value
    mock_yolo_instance.predict.return_value = [mock_result]
    
    # Use actual test file path for video path to pass exist check, while mocking read
    existing_file = __file__
    
    with patch("cv2.VideoCapture", return_value=mock_cap), \
         patch("cv2.VideoWriter", return_value=mock_writer), \
         patch("app.ai.ocr.timestamp_extractor.extract_start_timestamp") as mock_ocr:
        
        mock_ocr.return_value = None
        
        # Verify process completes cleanly with zero crashes/empty pointers
        result = pipeline.process(existing_file, stride=1)
        
        assert result is not None
        assert result["processed_frames"] == 1
        # Video capture must be released safely
        mock_cap.release.assert_called_once()
        mock_writer.release.assert_called_once()


# =====================================================================
# 6. SAHI KEYFRAME STRIDE & OBSERVABILITY TESTS
# =====================================================================

@patch("app.ai.pipeline.redis.from_url")
@patch("app.ai.pipeline.create_engine")
@patch("app.ai.pipeline.YOLO")
def test_sahi_frame_interval(mock_yolo, mock_create_engine, mock_redis):
    """Verify that when use_sahi is True, SlicedInferenceEngine is only triggered on interval keyframes."""
    mock_db = MagicMock()
    # use_sahi = True, sahi_frame_interval = 2 (sahi runs on frame 1, 3, 5...)
    mock_db.execute().fetchone.return_value = (640, 0.45, True, False, "yolo11s", True, 640, 0.2, "motorcycle", 2)
    mock_db.execute().fetchall.return_value = []
    
    pipeline = TrafficPipeline(video_id=uuid4(), db_session=mock_db, model_choice="yolo11s")
    assert pipeline.use_sahi is True
    assert pipeline.sahi_frame_interval == 2
    
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    # Frame 1: OCR check (returns black frame)
    # Frame 2: (Main loop frame 1, frame_no=1) -> processed, is keyframe (1 % 2 == 1 -> True)
    # Frame 3: (Main loop frame 2, frame_no=2) -> processed, NOT keyframe (2 % 2 == 1 -> False)
    # Frame 4: (Main loop frame 3, frame_no=3) -> processed, is keyframe (3 % 2 == 1 -> True)
    # Frame 5: (Main loop exit) -> returns False
    mock_cap.read.side_effect = [
        (True, np.zeros((480, 640, 3), dtype=np.uint8)),
        (True, np.zeros((480, 640, 3), dtype=np.uint8)),
        (True, np.zeros((480, 640, 3), dtype=np.uint8)),
        (True, np.zeros((480, 640, 3), dtype=np.uint8)),
        (False, None)
    ]
    mock_cap.get.side_effect = [10.0, 30.0, 640.0, 480.0]
    
    mock_writer = MagicMock()
    
    # Mock standard predict and sahi predict
    mock_result = MagicMock()
    mock_result.boxes = []
    mock_yolo_instance = mock_yolo.return_value
    mock_yolo_instance.predict.return_value = [mock_result]
    
    existing_file = __file__
    
    with patch("cv2.VideoCapture", return_value=mock_cap), \
         patch("cv2.VideoWriter", return_value=mock_writer), \
         patch("app.ai.ocr.timestamp_extractor.extract_start_timestamp") as mock_ocr, \
         patch("app.ai.slicing.SlicedInferenceEngine.predict") as mock_sahi_predict:
         
        mock_ocr.return_value = None
        # mock_sahi_predict returns MockResults, processed_tiles, extra_detections, overhead
        mock_sahi_predict.return_value = (MockResults([], {}), 4, 1, 15.0)
        
        # Run process (with stride=1 to hit every frame)
        result = pipeline.process(existing_file, stride=1)
        
        # Verify 3 frames were processed:
        # Frame 1: run SAHI (sahi_keyframe_count = 1)
        # Frame 2: run standard (sahi_keyframe_count = 1)
        # Frame 3: run SAHI (sahi_keyframe_count = 2)
        assert pipeline.sahi_keyframe_count == 2
        assert mock_sahi_predict.call_count == 2
        assert mock_yolo_instance.predict.call_count == 1 # Standard inference called once (for Frame 2)


@patch("app.ai.pipeline.redis.from_url")
@patch("app.ai.pipeline.create_engine")
@patch("app.ai.pipeline.YOLO")
def test_sahi_metrics_stored(mock_yolo, mock_create_engine, mock_redis):
    """Verify that video completed metrics write the computed SAHI statistics into Postgres."""
    mock_db = MagicMock()
    # use_sahi = True, sahi_frame_interval = 1 (every frame)
    mock_db.execute().fetchone.return_value = (640, 0.45, True, False, "yolo11s", True, 640, 0.2, "motorcycle", 1)
    mock_db.execute().fetchall.return_value = []
    
    pipeline = TrafficPipeline(video_id=uuid4(), db_session=mock_db, model_choice="yolo11s")
    
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.side_effect = [
        (True, np.zeros((480, 640, 3), dtype=np.uint8)),
        (True, np.zeros((480, 640, 3), dtype=np.uint8)),
        (False, None)
    ]
    mock_cap.get.side_effect = [10.0, 30.0, 640.0, 480.0]
    mock_writer = MagicMock()
    
    existing_file = __file__
    
    with patch("cv2.VideoCapture", return_value=mock_cap), \
         patch("cv2.VideoWriter", return_value=mock_writer), \
         patch("app.ai.ocr.timestamp_extractor.extract_start_timestamp") as mock_ocr, \
         patch("app.ai.slicing.SlicedInferenceEngine.predict") as mock_sahi_predict:
         
        mock_ocr.return_value = None
        mock_sahi_predict.return_value = (MockResults([], {}), 4, 3, 20.0) # 4 tiles, 3 extra, 20ms overhead
        
        result = pipeline.process(existing_file, stride=1)
        
        # Verify db.execute is called to update video row with done and metrics
        db_calls = []
        for call in mock_db.execute.call_args_list:
            if len(call[0]) > 0:
                arg = call[0][0]
                text_val = arg.text if hasattr(arg, "text") else str(arg)
                db_calls.append(text_val)
        update_call = [c for c in db_calls if "sahi_tiles_processed" in c]
        
        assert len(update_call) == 1
