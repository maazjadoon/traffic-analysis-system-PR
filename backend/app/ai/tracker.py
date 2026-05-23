import supervision as sv
from app.core.config import settings

class TrafficTracker:
    """Wrapper around Roboflow Supervision's ByteTrack implementation."""
    def __init__(self):
        self.tracker = sv.ByteTrack(
            track_thresh=settings.BYTE_TRACK_THRESH,
            match_thresh=settings.BYTE_MATCH_THRESH,
            frame_rate=30,
            # Keep tracks alive for 3 s (90 frames at 30 fps) before expiring.
            # Default is 30 frames (1 s), which causes frequent re-ID churn when
            # vehicles briefly leave frame or are occluded.
            track_buffer=90,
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
