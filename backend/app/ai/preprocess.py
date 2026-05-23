import cv2
import numpy as np

def calculate_brightness(frame: np.ndarray) -> float:
    """Calculate the average brightness of a frame using the grayscale conversion."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))

def apply_clahe(frame: np.ndarray, clip_limit: float = 2.0, grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) on the L channel of LAB space.
    This increases local contrast while preserving color balance.
    """
    # Convert BGR to LAB color space
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    # Create CLAHE object and apply to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    cl = clahe.apply(l_channel)
    
    # Merge channels and convert back to BGR
    merged = cv2.merge((cl, a_channel, b_channel))
    enhanced_frame = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced_frame

def preprocess_frame(frame: np.ndarray, brightness_threshold: float = 75.0) -> tuple[np.ndarray, bool]:
    """
    Preprocess the frame: Check if it is low-light, and apply CLAHE conditionally.
    Returns (processed_frame, was_enhanced_bool).
    """
    if frame is None:
        return None, False
        
    brightness = calculate_brightness(frame)
    if brightness < brightness_threshold:
        # Low light frame detected, enhance it
        enhanced = apply_clahe(frame)
        return enhanced, True
        
    return frame, False
