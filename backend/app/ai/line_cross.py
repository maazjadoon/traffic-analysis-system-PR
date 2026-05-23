from typing import List, Dict, Tuple, Optional
from uuid import UUID

class Point:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def to_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)


def ccw(A: Point, B: Point, C: Point) -> float:
    """
    Calculate the cross product of vector AB and AC.
    Returns:
      > 0: counter-clockwise (C is to the left of directed line AB)
      < 0: clockwise (C is to the right of directed line AB)
      = 0: collinear
    """
    return (C.y - A.y) * (B.x - A.x) - (C.x - A.x) * (B.y - A.y)


def check_segment_intersection(A: Point, B: Point, C: Point, D: Point) -> bool:
    """
    Check if segment AB (vehicle track) and segment CD (line segment) intersect.
    Using standard cross-product CCW orientation test.
    """
    ccw_c = ccw(A, B, C)
    ccw_d = ccw(A, B, D)
    ccw_a = ccw(C, D, A)
    ccw_b = ccw(C, D, B)

    # Standard intersection condition
    return (((ccw_c > 0 and ccw_d < 0) or (ccw_c < 0 and ccw_d > 0)) and
            ((ccw_a > 0 and ccw_b < 0) or (ccw_a < 0 and ccw_b > 0)))


class LineCrossingDetector:
    def __init__(self, debounce_frames: int = 30):
        self.debounce_frames = debounce_frames
        # Map: (track_id, path_id) -> last_crossed_frame_no
        self.last_crossed: Dict[Tuple[int, UUID], int] = {}

    def clear_debounce(self):
        """Reset internal debounce mapping"""
        self.last_crossed.clear()

    def detect_crossing(
        self,
        track_id: int,
        prev_pt: Tuple[float, float],
        curr_pt: Tuple[float, float],
        path_id: UUID,
        polyline_pts: List[Dict[str, float]],
        frame_no: int
    ) -> Optional[str]:
        """
        Check if a vehicle's motion segment (prev_pt -> curr_pt) crossed any segment of the polyline.
        Returns:
          "A_TO_B" or "B_TO_A" if crossing detected and not debounced, else None
        """
        # 1. Debounce check
        debounce_key = (track_id, path_id)
        if debounce_key in self.last_crossed:
            if frame_no - self.last_crossed[debounce_key] < self.debounce_frames:
                return None

        # Convert vehicle points
        A = Point(prev_pt[0], prev_pt[1])
        B = Point(curr_pt[0], curr_pt[1])

        # 2. Iterate through polyline segments
        for i in range(len(polyline_pts) - 1):
            C = Point(polyline_pts[i]["x"], polyline_pts[i]["y"])
            D = Point(polyline_pts[i + 1]["x"], polyline_pts[i + 1]["y"])

            if check_segment_intersection(A, B, C, D):
                # 3. Determine crossing direction
                # Using the cross product of the polyline vector CD and the starting point A.
                # If ccw(C, D, A) > 0, A lies on "Side A" (counter-clockwise/left).
                # Since we crossed, B lies on the opposite side.
                ccw_val = ccw(C, D, A)
                
                direction = "A_TO_B" if ccw_val > 0 else "B_TO_A"

                # Update debounce
                self.last_crossed[debounce_key] = frame_no
                return direction

        return None
