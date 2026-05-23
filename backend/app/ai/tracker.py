import supervision as sv
from app.core.config import settings

class TrafficTracker:
    """Wrapper around Roboflow Supervision's ByteTrack implementation."""
    def __init__(self):
        self.tracker = sv.ByteTrack(
            track_thresh=settings.BYTE_TRACK_THRESH,
            match_thresh=settings.BYTE_MATCH_THRESH,
            frame_rate=30  # Standard frame rate assumption
        )

    def update(self, detections: sv.Detections) -> sv.Detections:
        """
        Update the tracker with the new detections from a frame.
        Returns supervision Detections with stable tracker_ids.
        """
        if len(detections) == 0:
            # If no detections, return empty detections but with tracking intact
            return detections
            
        tracked_detections = self.tracker.update_with_detections(detections)
        return tracked_detections
