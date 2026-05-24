import cv2
import re
import numpy as np
from datetime import datetime, timedelta

class CCTVTimestampExtractor:
    def __init__(self):
        self.reader = None
        self._ocr_initialized = False

    def _init_ocr(self):
        """Lazy init of EasyOCR to prevent slowing down application startup."""
        if self._ocr_initialized:
            return
        try:
            import easyocr
            # Initialize for English with GPU acceleration if available
            self.reader = easyocr.Reader(['en'], gpu=True)
            print("[OCR] EasyOCR successfully initialized with GPU/CPU acceleration.")
        except ImportError:
            print("[OCR Warning] easyocr not installed. Falling back to video timeline tracking.")
        except Exception as e:
            print(f"[OCR Warning] Failed to initialize EasyOCR: {e}. Falling back.")
        finally:
            self._ocr_initialized = True

    def extract_start_timestamp(self, first_frame_path_or_img) -> datetime:
        """
        Crop the top and bottom regions of the first frame where CCTV timestamps 
        are typically stamped, run OCR, parse the datetime, and return it.
        """
        # Load image if file path is provided
        if isinstance(first_frame_path_or_img, str):
            img = cv2.imread(first_frame_path_or_img)
        else:
            img = first_frame_path_or_img

        if img is None:
            return datetime.now()

        self._init_ocr()

        # Fallback date-time
        fallback_dt = datetime.now()

        if self.reader is None:
            return fallback_dt

        h, w = img.shape[:2]
        # Crop candidates: top 12% and bottom 12% of the frame (typical text overlay areas)
        crops = [
            img[0:int(h * 0.12), 0:w],  # Top header
            img[int(h * 0.88):h, 0:w]   # Bottom footer
        ]

        # Standard date time regex patterns (e.g. YYYY-MM-DD HH:MM:SS, DD/MM/YYYY HH:MM:SS)
        patterns = [
            r'(\d{4})[-/.](\d{2})[-/.](\d{2})\s+(\d{2}):(\d{2}):(\d{2})',  # YYYY-MM-DD HH:MM:SS
            r'(\d{2})[-/.](\d{2})[-/.](\d{4})\s+(\d{2}):(\d{2}):(\d{2})'   # DD-MM-YYYY HH:MM:SS
        ]

        for idx, crop in enumerate(crops):
            try:
                # Convert to grayscale for better OCR accuracy
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                # Run OCR
                results = self.reader.readtext(gray)
                for bbox, text_str, confidence in results:
                    if not text_str:
                        continue
                    
                    # Clean text
                    cleaned = re.sub(r'[^a-zA-Z0-9\s:.-/]', '', text_str).strip()
                    # Apply regex matching
                    for pat in patterns:
                        match = re.search(pat, cleaned)
                        if match:
                            groups = match.groups()
                            try:
                                if len(groups[0]) == 4: # YYYY-MM-DD
                                    parsed_dt = datetime(
                                        year=int(groups[0]), month=int(groups[1]), day=int(groups[2]),
                                        hour=int(groups[3]), minute=int(groups[4]), second=int(groups[5])
                                    )
                                else: # DD-MM-YYYY
                                    parsed_dt = datetime(
                                        year=int(groups[2]), month=int(groups[1]), day=int(groups[0]),
                                        hour=int(groups[3]), minute=int(groups[4]), second=int(groups[5])
                                    )
                                print(f"[OCR SUCCESS] Extracted start wall-clock time from frame: {parsed_dt}")
                                return parsed_dt
                            except ValueError:
                                continue
            except Exception as ocr_err:
                print(f"[OCR Error] Crop {idx} extraction failed: {ocr_err}")

        # If OCR fails to parse a date, try to extract any time pattern (HH:MM:SS) 
        # and pair it with today's date
        for crop in crops:
            try:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                results = self.reader.readtext(gray)
                for bbox, text_str, confidence in results:
                    time_match = re.search(r'(\d{2}):(\d{2}):(\d{2})', text_str)
                    if time_match:
                        h_val, m_val, s_val = map(int, time_match.groups())
                        now = datetime.now()
                        parsed_dt = datetime(now.year, now.month, now.day, h_val, m_val, s_val)
                        print(f"[OCR PARTIAL SUCCESS] Extracted time {text_str}, pairing with today: {parsed_dt}")
                        return parsed_dt
            except Exception:
                pass

        print("[OCR] No timestamp detected. Using fallback datetime.")
        return fallback_dt

# Global singleton
timestamp_extractor = CCTVTimestampExtractor()
