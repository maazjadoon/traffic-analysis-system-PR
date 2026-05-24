import cv2
import numpy as np

def calculate_brightness(frame: np.ndarray) -> float:
    """Calculate the average brightness of a frame using the grayscale conversion."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))

def apply_clahe(frame: np.ndarray, clip_limit: float = 2.0, grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) on the Y channel of YCrCb space.
    This prevents high-beam headlights from blinding the CLAHE function by boosting environmental
    contrast locally without blowing out overexposed white pixels.
    """
    # Convert BGR to YCrCb space
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y_channel, cr_channel, cb_channel = cv2.split(ycrcb)
    
    # Create CLAHE object and apply specifically to the luminance (Y) channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    enhanced_y = clahe.apply(y_channel)
    
    # Merge channels and convert back to BGR
    merged = cv2.merge((enhanced_y, cr_channel, cb_channel))
    enhanced_frame = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)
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
