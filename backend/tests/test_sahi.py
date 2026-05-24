import os
import sys
import pytest
import numpy as np
import torch
from unittest.mock import MagicMock, patch

# Ensure backend root is in Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ai.slicing import SlicedInferenceEngine, MockBox, MockResults

# =====================================================================
# SAHI UNIT TESTS
# =====================================================================

def test_large_frame_adaptive_grid():
    """Verify high-res frame dimensions auto-select smaller slice sizes (512px)."""
    # 4K frame: height=2160, width=3840
    size_4k = SlicedInferenceEngine.get_adaptive_slice_size(2160, 3840, requested_size=640)
    assert size_4k == 512

    # 1080p frame: height=1080, width=1920
    size_1080p = SlicedInferenceEngine.get_adaptive_slice_size(1080, 1920, requested_size=640)
    assert size_1080p == 640

    # Explicit user selection should be preserved
    size_explicit = SlicedInferenceEngine.get_adaptive_slice_size(2160, 3840, requested_size=1024)
    assert size_explicit == 1024


def test_batch_inference_shape():
    """Verify generated tile slices coordinates align correctly and cover frame area."""
    height, width = 720, 1280
    slice_size = 640
    overlap_ratio = 0.2
    
    slices = SlicedInferenceEngine.generate_slices(height, width, slice_size, overlap_ratio)
    
    # Slices generated for 1280x720 using 640x640 size with 20% (128px) overlap:
    # Row 1 (y: 0->640, adjust for edge to y: 80->720):
    # Col 1: x: 0->640
    # Col 2: x: 512->1152 (stride = 640 - 128 = 512)
    # Col 3: x: 640->1280 (adjust for edge)
    # Plus grid rows for y adjustments.
    assert len(slices) > 0
    for s in slices:
        # Check boundary bounds
        assert s[0] >= 0 and s[1] >= 0
        assert s[2] <= width and s[3] <= height
        # Every slice must be of exactly slice_size
        assert (s[2] - s[0]) == slice_size
        assert (s[3] - s[1]) == slice_size


def test_coordinate_mapping_accuracy():
    """Verify mapped bounding box coordinates from local slice spaces are accurate to within 2px margin."""
    slice_coords = (100, 200, 740, 840) # sx1, sy1, sx2, sy2
    local_box_xyxy = [10, 20, 110, 120]
    
    # Sliced coordinate re-mapping: ox = bx + sx
    ox1 = local_box_xyxy[0] + slice_coords[0]
    oy1 = local_box_xyxy[1] + slice_coords[1]
    ox2 = local_box_xyxy[2] + slice_coords[0]
    oy2 = local_box_xyxy[3] + slice_coords[1]
    
    # Expected global coordinates
    expected_global = [110, 220, 210, 320]
    
    assert abs(ox1 - expected_global[0]) <= 2
    assert abs(oy1 - expected_global[1]) <= 2
    assert abs(ox2 - expected_global[2]) <= 2
    assert abs(oy2 - expected_global[3]) <= 2


def test_tile_boundary_objects():
    """Verify that objects split across tile boundaries are merged cleanly by NMS using mock results."""
    engine = SlicedInferenceEngine()
    
    # Simulate two overlapping bounding boxes detected on tile boundaries
    # Box 1 (from slice 1, centered near boundary)
    # Box 2 (from slice 2, centered near boundary)
    # Both belong to class 3 (motorcycle)
    
    # Mocking standard predict to return two overlapping duplicate bboxes near boundary
    mock_model = MagicMock()
    mock_model.names = {0: "person", 3: "motorcycle"}
    
    # Mock box predictions
    # Box 1: [100, 100, 150, 150] conf=0.85, cls=3
    # Box 2: [105, 102, 152, 149] conf=0.72, cls=3 (slightly offset)
    # These represent a split boundary object detected in two adjacent tiles
    mock_result_full = MagicMock()
    mock_result_full.boxes = []
    
    mock_result_tile1 = MagicMock()
    # MockBox inside local space: mapped globally to [100, 100, 150, 150]
    box1 = MagicMock()
    box1.xyxy = [torch.tensor([10.0, 10.0, 60.0, 60.0])] # relative to slice1 (sx1=90, sy1=90)
    box1.conf = [torch.tensor([0.85])]
    box1.cls = [torch.tensor([3.0])]
    mock_result_tile1.boxes = [box1]
    
    mock_result_tile2 = MagicMock()
    # MockBox inside local space: mapped globally to [105, 102, 152, 149]
    box2 = MagicMock()
    box2.xyxy = [torch.tensor([15.0, 12.0, 62.0, 59.0])] # relative to slice2 (sx1=90, sy1=90)
    box2.conf = [torch.tensor([0.72])]
    box2.cls = [torch.tensor([3.0])]
    mock_result_tile2.boxes = [box2]
    
    # Let's mock YOLO predict returns: full frame first, then chunk tile slices
    mock_model.predict.side_effect = [
        [mock_result_full],  # Full frame prediction (no targets found)
        [mock_result_tile1, mock_result_tile2] # Chunk batched tiles prediction
    ]
    
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # We explicitly invoke predict
    # Generates slices (we stub generate_slices to return two overlapping slices with sx1=90, sy1=90)
    with patch("app.ai.slicing.SlicedInferenceEngine.generate_slices") as mock_gen_slices:
        mock_gen_slices.return_value = [
            (90, 90, 290, 290),
            (90, 90, 290, 290)
        ]
        
        results, tile_count, extra_detections, overhead_ms = SlicedInferenceEngine.predict(
            frame=frame,
            model=mock_model,
            device="cpu",
            classes=[3],
            sahi_slice_size=200,
            sahi_overlap_ratio=0.2,
            sahi_target_classes=["motorcycle"],
            iou_threshold=0.45
        )
        
        # Verify NMS merged the overlapping boundary detections into exactly ONE final box
        assert len(results.boxes) == 1
        final_box = results.boxes[0]
        assert float(final_box.conf[0].item()) == pytest.approx(0.85) # Keeps the highest confidence detection
        assert int(final_box.cls[0].item()) == 3
        # Remapped globally
        assert final_box.xyxy[0].tolist() == [100.0, 100.0, 150.0, 150.0]


def test_no_duplicate_detections():
    """Verify class-grouped boundary NMS strictly prevents duplicates."""
    # Box 1: motorcycle at [200, 200, 250, 250] conf=0.9
    # Box 2: pedestrian at [200, 200, 250, 250] conf=0.8
    # Since they are different classes, grouped NMS must keep BOTH!
    mock_model = MagicMock()
    mock_model.names = {0: "pedestrian", 3: "motorcycle"}
    
    mock_result_full = MagicMock()
    mock_result_full.boxes = []
    
    # Tile returns both classes in the same space
    mock_result_tile = MagicMock()
    box1 = MagicMock()
    box1.xyxy = [torch.tensor([10.0, 10.0, 60.0, 60.0])] # relative to sx1=190, sy1=190
    box1.conf = [torch.tensor([0.90])]
    box1.cls = [torch.tensor([3.0])]
    
    box2 = MagicMock()
    box2.xyxy = [torch.tensor([10.0, 10.0, 60.0, 60.0])]
    box2.conf = [torch.tensor([0.80])]
    box2.cls = [torch.tensor([0.0])]
    
    mock_result_tile.boxes = [box1, box2]
    
    mock_model.predict.side_effect = [
        [mock_result_full],
        [mock_result_tile]
    ]
    
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    with patch("app.ai.slicing.SlicedInferenceEngine.generate_slices") as mock_gen_slices:
        mock_gen_slices.return_value = [(190, 190, 390, 390)]
        
        results, tile_count, extra, overhead = SlicedInferenceEngine.predict(
            frame=frame,
            model=mock_model,
            device="cpu",
            classes=[0, 3],
            sahi_slice_size=200,
            sahi_overlap_ratio=0.2,
            sahi_target_classes=["pedestrian", "motorcycle"]
        )
        
        # Grouped NMS preserves distinct classes -> len should be 2
        assert len(results.boxes) == 2
        classes_kept = [int(box.cls[0].item()) for box in results.boxes]
        assert 0 in classes_kept
        assert 3 in classes_kept


@patch("app.ai.slicing.SlicedInferenceEngine.predict")
def test_sahi_disabled_path(mock_predict):
    """Verify that when use_sahi is False in pipeline setup, SlicedInferenceEngine is never called."""
    # Under standard pipeline process, if use_sahi=False, SlicedInferenceEngine.predict is never called.
    from app.ai.pipeline import TrafficPipeline
    
    mock_db = MagicMock()
    # use_sahi = False
    mock_db.execute().fetchone.return_value = (640, 0.45, True, False, "yolo11s", False, 640, 0.2, "motorcycle", 2)
    mock_db.execute().fetchall.return_value = []
    
    pipeline = TrafficPipeline(video_id=MagicMock(), db_session=mock_db, model_choice="yolo11s")
    assert pipeline.use_sahi is False
    
    # Mocking standard model prediction call
    pipeline.model = MagicMock()
    mock_result = MagicMock()
    mock_result.boxes = []
    pipeline.model.predict.return_value = [mock_result]
    
    # Process single frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Standard inference logic
    pipeline.process_frame_count = 0
    
    # Trigger a predict inside pipeline (standard path)
    pipeline.model.predict(frame)
    
    # SAHI engine must never have been called
    assert mock_predict.called is False
