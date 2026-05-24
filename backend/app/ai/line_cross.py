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


def on_segment(p: Point, q: Point, r: Point) -> bool:
    """Check if point q lies on line segment pr (assuming they are collinear)"""
    return (min(p.x, r.x) <= q.x <= max(p.x, r.x) and
            min(p.y, r.y) <= q.y <= max(p.y, r.y))


def intersect(A: Point, B: Point, P1: Point, P2: Point) -> bool:
    """
    Check if segment AB (vehicle track) and segment P1P2 (counting line segment) intersect.
    Uses continuous line segment intersection math to handle:
      1. High-velocity teleportation past the counting line
      2. Collinear and parallel paths (no division by zero)
      3. Stationary paths / coordinate noise
    """
    d1 = ccw(P1, P2, A)
    d2 = ccw(P1, P2, B)
    d3 = ccw(A, B, P1)
    d4 = ccw(A, B, P2)

    # General intersection condition (endpoints lie on opposite sides of each other's lines)
    if (((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and
        ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))):
        return True

    # Special Collinear Cases
    if d1 == 0 and on_segment(P1, A, P2):
        return True
    if d2 == 0 and on_segment(P1, B, P2):
        return True
    if d3 == 0 and on_segment(A, P1, B):
        return True
    if d4 == 0 and on_segment(A, P2, B):
        return True

    return False


def check_segment_intersection(A: Point, B: Point, C: Point, D: Point) -> bool:
    """
    Check if segment AB (vehicle track) and segment CD (line segment) intersect.
    Delegates to the robust continuous intersect implementation for backwards compatibility.
    """
    return intersect(A, B, C, D)


class LineCrossingDetector:
    def __init__(self, debounce_frames: int = 30):
        self.debounce_frames = debounce_frames
        # Map: (track_id, path_id) -> last_crossed_frame_no
        self.last_crossed: Dict[Tuple[int, UUID], int] = {}
        # Persistent cache of crossed track IDs to prevent ping-pong counting
        self.tracked_crossings: Dict[Tuple[int, UUID], int] = {}

    def clear_debounce(self):
        """Reset internal debounce & crossings mapping"""
        self.last_crossed.clear()
        self.tracked_crossings.clear()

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
          "A_TO_B" or "B_TO_A" if crossing detected and not debounced/cooled-off, else None
        """
        # 1. Trajectory Jitter & Ping-Pong Counting persistent cooling-off (150 frames)
        crossing_key = (track_id, path_id)
        if crossing_key in self.tracked_crossings:
            if frame_no - self.tracked_crossings[crossing_key] < 150:
                return None

        # 2. Debounce check
        debounce_key = (track_id, path_id)
        if debounce_key in self.last_crossed:
            if frame_no - self.last_crossed[debounce_key] < self.debounce_frames:
                return None

        # Convert vehicle points
        A = Point(prev_pt[0], prev_pt[1])
        B = Point(curr_pt[0], curr_pt[1])

        # 3. Iterate through polyline segments
        for i in range(len(polyline_pts) - 1):
            C = Point(polyline_pts[i]["x"], polyline_pts[i]["y"])
            D = Point(polyline_pts[i + 1]["x"], polyline_pts[i + 1]["y"])

            if intersect(A, B, C, D):
                # 4. Determine crossing direction
                # Using the cross product of the polyline vector CD and the starting point A.
                # If ccw(C, D, A) > 0, A lies on "Side A" (counter-clockwise/left).
                # Since we crossed, B lies on the opposite side.
                ccw_val = ccw(C, D, A)
                
                direction = "A_TO_B" if ccw_val >= 0 else "B_TO_A"

                # Update debounce and cooling-off
                self.last_crossed[debounce_key] = frame_no
                self.tracked_crossings[crossing_key] = frame_no
                return direction

        return None
