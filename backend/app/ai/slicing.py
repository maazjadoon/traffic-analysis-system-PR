import os
import time
import torch
import numpy as np
import cv2
from ultralytics import YOLO

class MockBox:
    def __init__(self, xyxy, conf, cls):
        # Keeps format 100% identical to Ultralytics Result boxes for downstream pipeline
        self.xyxy = torch.tensor([xyxy])
        self.conf = torch.tensor([conf])
        self.cls = torch.tensor([cls])

class MockResults:
    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names

class SlicedInferenceEngine:
    @staticmethod
    def get_adaptive_slice_size(frame_height: int, frame_width: int, requested_size: int = 640) -> int:
        """
        Adaptive Grid Logic: Calculates ideal slice dimensions dynamically.
        For inputs > 1080p (height), auto-selects 512px; for 720p or lower, defaults to 640px.
        """
        # If user explicitly requested something else (e.g. 512 or 1024), honor it
        if requested_size in [512, 1024, 1280]:
            return requested_size
        
        if frame_height > 1080:
            return 512
        else:
            return 640

    @staticmethod
    def generate_slices(height: int, width: int, slice_size: int, overlap_ratio: float) -> list:
        """Generates coordinates for overlapping grid tiles."""
        slices = []
        x_overlap = int(slice_size * overlap_ratio)
        y_overlap = int(slice_size * overlap_ratio)
        
        x_stride = slice_size - x_overlap
        y_stride = slice_size - y_overlap
        
        y_start = 0
        while y_start < height:
            y_end = min(y_start + slice_size, height)
            if y_end - y_start < slice_size and y_start > 0:
                y_start = max(0, y_end - slice_size)
                
            x_start = 0
            while x_start < width:
                x_end = min(x_start + slice_size, width)
                if x_end - x_start < slice_size and x_start > 0:
                    x_start = max(0, x_end - slice_size)
                    
                slices.append((x_start, y_start, x_end, y_end))
                
                if x_end >= width:
                    break
                x_start += x_stride
                
            if y_end >= height:
                break
            y_start += y_stride
            
        return slices

    @staticmethod
    def is_near_boundary(x1, y1, x2, y2, slice_coords, border_limit=20) -> bool:
        """Boundary check helper: Returns true if bbox center sits within border_limit px of a tile border."""
        sx1, sy1, sx2, sy2 = slice_coords
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        
        # Localize relative to tile coordinate boundaries
        rx = cx - sx1
        ry = cy - sy1
        tile_w = sx2 - sx1
        tile_h = sy2 - sy1
        
        return (rx < border_limit or rx > (tile_w - border_limit) or
                ry < border_limit or ry > (tile_h - border_limit))

    @staticmethod
    def predict(
        frame: np.ndarray,
        model: YOLO,
        device: str = "cpu",
        half: bool = False,
        classes: list = None,
        conf_threshold: float = 0.45,
        sahi_slice_size: int = 640,
        sahi_overlap_ratio: float = 0.2,
        sahi_target_classes: list = None,
        iou_threshold: float = 0.45
    ) -> tuple:
        """
        Executes Sliced Aided Hyper Inference (SAHI) with class-filtering,
        adaptive grids, boundary NMS, and GPU VRAM protection.
        Returns a tuple: (MockResults object, processed_tiles_count, extra_detections_count, overhead_ms)
        """
        t_start = time.time()
        
        if sahi_target_classes is None:
            sahi_target_classes = ["motorcycle", "bicycle", "pedestrian"]
            
        h, w = frame.shape[:2]
        
        # 1. Resolve adaptive grid size
        slice_size = SlicedInferenceEngine.get_adaptive_slice_size(h, w, sahi_slice_size)
        
        # 2. Run standard full-frame prediction first
        try:
            full_results = model.predict(
                frame,
                device=device,
                half=half,
                verbose=False,
                classes=classes,
                conf=conf_threshold
            )
        except RuntimeError as e:
            # Safe fallback if CUDA OOM on full-frame
            if "out of memory" in str(e).lower() and device == "cuda":
                print("[SAHI GPU-OOM] Full frame predict failed, falling back to CPU.")
                torch.cuda.empty_cache()
                device = "cpu"
                half = False
                model.to("cpu")
                full_results = model.predict(
                    frame,
                    device="cpu",
                    half=False,
                    verbose=False,
                    classes=classes,
                    conf=conf_threshold
                )
            else:
                raise e

        full_res = full_results[0]
        full_frame_boxes = []
        
        # Parse full frame detections
        target_detected_count = 0
        has_low_conf_targets = False
        
        if full_res.boxes is not None:
            for box in full_res.boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                cls_id = int(box.cls[0].item())
                if full_res.names and cls_id in full_res.names:
                    cls_name = full_res.names[cls_id]
                elif model.names and cls_id in model.names:
                    cls_name = model.names[cls_id]
                else:
                    cls_name = "vehicle"
                
                # Class normalizations
                if cls_name == "motorbike": cls_name = "motorcycle"
                elif cls_name == "person": cls_name = "pedestrian"
                
                full_frame_boxes.append([bx1, by1, bx2, by2, conf, cls_id, cls_name])
                
                if cls_name in sahi_target_classes:
                    target_detected_count += 1
                    if conf < 0.60:
                        has_low_conf_targets = True

        # **Class-Selective SAHI Constraint**: Only run tile predictions if target classes 
        # are underdetected OR confidence is low for those classes.
        trigger_sahi = (target_detected_count == 0 or has_low_conf_targets)
        
        if not trigger_sahi:
            # Skip SAHI entirely to save massive compute!
            overhead_ms = (time.time() - t_start) * 1000.0
            keep_boxes = [MockBox(b[:4], b[4], b[5]) for b in full_frame_boxes]
            return MockResults(keep_boxes, model.names), 0, 0, overhead_ms

        # 3. Generate adaptive overlapping grid slices
        slices = SlicedInferenceEngine.generate_slices(h, w, slice_size, sahi_overlap_ratio)
        tile_count = len(slices)
        
        # 4. **GPU Memory Guard**: Calculate total batched tensor size.
        # If VRAM allocation is tight, auto-chunk or process in CPU.
        gpu_allocated = 0.0
        gpu_max = 0.0
        if device == "cuda" and torch.cuda.is_available():
            gpu_allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            gpu_max = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
            
        estimated_vram_overhead = (tile_count * slice_size * slice_size * 3 * 4) / (1024 ** 2) # approx size of tensor
        
        run_device = device
        run_half = half
        
        if device == "cuda" and (gpu_allocated + estimated_vram_overhead) > (0.80 * gpu_max):
            print(f"[SAHI VRAM GUARD] GPU memory limit warning! Estimated VRAM overhead={estimated_vram_overhead:.1f}MB, Allocated={gpu_allocated:.1f}MB, Max={gpu_max:.1f}MB. Splitting into smaller processing batches.")
            # We can process tiles in chunks of 4 to prevent OOM
            batch_size = 4
        else:
            batch_size = tile_count

        tile_boxes = []
        
        # 5. Process tile inference
        try:
            # Crop overlapping tiles
            crops = [frame[y1:y2, x1:x2] for (x1, y1, x2, y2) in slices]
            
            # Batch process in chunks to guard VRAM if required
            for chunk_idx in range(0, tile_count, batch_size):
                chunk_crops = crops[chunk_idx:chunk_idx + batch_size]
                chunk_slices = slices[chunk_idx:chunk_idx + batch_size]
                
                batch_results = model.predict(
                    chunk_crops,
                    device=run_device,
                    half=run_half,
                    verbose=False,
                    classes=classes,
                    conf=conf_threshold
                )
                
                # Ingest tile detections
                for idx, slice_coords in enumerate(chunk_slices):
                    sx1, sy1, _, _ = slice_coords
                    res = batch_results[idx]
                    
                    if res.boxes is not None:
                        for box in res.boxes:
                            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                            conf = float(box.conf[0].item())
                            cls_id = int(box.cls[0].item())
                            if res.names and cls_id in res.names:
                                cls_name = res.names[cls_id]
                            elif model.names and cls_id in model.names:
                                cls_name = model.names[cls_id]
                            else:
                                cls_name = "vehicle"
                            
                            if cls_name == "motorbike": cls_name = "motorcycle"
                            elif cls_name == "person": cls_name = "pedestrian"
                            
                            # **Class-Selective Tiling**: ONLY keep detections that belong to target classes!
                            # This completely avoids false positive duplication on large objects.
                            if cls_name not in sahi_target_classes:
                                continue
                                
                            # Map coordinates back to original frame space
                            ox1 = bx1 + sx1
                            oy1 = by1 + sy1
                            ox2 = bx2 + sx1
                            oy2 = by2 + sy1
                            
                            # Boundary detection check
                            is_boundary = SlicedInferenceEngine.is_near_boundary(bx1, by1, bx2, by2, slice_coords)
                            
                            tile_boxes.append([ox1, oy1, ox2, oy2, conf, cls_id, cls_name, is_boundary])
                            
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and device == "cuda":
                # CPU Fallback Safeguard
                print("[SAHI GPU-OOM Exception] GPU out of memory inside batched inference! Retrying with CPU.")
                torch.cuda.empty_cache()
                run_device = "cpu"
                run_half = False
                model.to("cpu")
                
                # Retry all tiles on CPU
                crops = [frame[y1:y2, x1:x2] for (x1, y1, x2, y2) in slices]
                batch_results = model.predict(
                    crops,
                    device="cpu",
                    half=False,
                    verbose=False,
                    classes=classes,
                    conf=conf_threshold
                )
                for idx, slice_coords in enumerate(slices):
                    sx1, sy1, _, _ = slice_coords
                    res = batch_results[idx]
                    if res.boxes is not None:
                        for box in res.boxes:
                            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                            conf = float(box.conf[0].item())
                            cls_id = int(box.cls[0].item())
                            
                            if res.names and cls_id in res.names:
                                cls_name = res.names[cls_id]
                            elif model.names and cls_id in model.names:
                                cls_name = model.names[cls_id]
                            else:
                                cls_name = "vehicle"
                            
                            if cls_name == "motorbike": cls_name = "motorcycle"
                            elif cls_name == "person": cls_name = "pedestrian"
                            
                            if cls_name not in sahi_target_classes:
                                continue
                                
                            ox1 = bx1 + sx1
                            oy1 = by1 + sy1
                            ox2 = bx2 + sx1
                            oy2 = by2 + sy1
                            is_boundary = SlicedInferenceEngine.is_near_boundary(bx1, by1, bx2, by2, slice_coords)
                            tile_boxes.append([ox1, oy1, ox2, oy2, conf, cls_id, cls_name, is_boundary])
            else:
                raise e

        # 6. Merge full-frame detections and tile-slipped detections using **Boundary-Aware NMS**
        # Combine large full-frame detections (car, truck, bus) and tile target detections (motorcycle, bicycle, pedestrian)
        combined_boxes = []
        
        # Include large non-target full frame objects
        for b in full_frame_boxes:
            if b[6] not in sahi_target_classes:
                combined_boxes.append(b)
                
        # Merge target class detections (from both full-frame and slices)
        target_boxes = []
        for b in full_frame_boxes:
            if b[6] in sahi_target_classes:
                # Add false as default boundary checking for full frame boxes
                target_boxes.append(b + [False])
        for b in tile_boxes:
            target_boxes.append(b)

        if not target_boxes:
            keep_boxes = [MockBox(b[:4], b[4], b[5]) for b in combined_boxes]
            overhead_ms = (time.time() - t_start) * 1000.0
            return MockResults(keep_boxes, model.names), tile_count, 0, overhead_ms

        # Group target boxes by class and apply class-grouped NMS
        keep_target_boxes = []
        boxes_by_class = {}
        for box in target_boxes:
            cls_id = box[5]
            boxes_by_class.setdefault(cls_id, []).append(box)

        boundary_case_count = 0
        total_boundary_detections = 0
        
        for cls_id, cls_boxes in boxes_by_class.items():
            # Apply NMS
            cls_boxes = sorted(cls_boxes, key=lambda x: x[4], reverse=True)
            keep = []
            
            while len(cls_boxes) > 0:
                best = cls_boxes.pop(0)
                keep.append(best)
                
                # Check remaining boxes
                filtered = []
                for box in cls_boxes:
                    # **Boundary-Aware IoU logic**:
                    # If either box is a boundary case, enforce a much tighter IoU limit (0.3)
                    # to merge splits, otherwise standard 0.45.
                    is_boundary = best[7] or box[7]
                    current_iou_thresh = 0.30 if is_boundary else iou_threshold
                    
                    if is_boundary:
                        total_boundary_detections += 1

                    # Compute intersection coordinates
                    ix1 = max(best[0], box[0])
                    iy1 = max(best[1], box[1])
                    ix2 = min(best[2], box[2])
                    iy2 = min(best[3], box[3])
                    
                    iw = max(0.0, ix2 - ix1)
                    ih = max(0.0, iy2 - iy1)
                    inter = iw * ih
                    
                    area_best = (best[2] - best[0]) * (best[3] - best[1])
                    area_box = (box[2] - box[0]) * (box[3] - box[1])
                    union = area_best + area_box - inter
                    
                    iou = inter / union if union > 0 else 0.0
                    
                    if iou > current_iou_thresh:
                        if is_boundary:
                            boundary_case_count += 1
                    else:
                        filtered.append(box)
                cls_boxes = filtered
                
            keep_target_boxes.extend(keep)

        # Log boundary warning if too many edge duplicate collisions
        if total_boundary_detections > 0 and (boundary_case_count / total_boundary_detections) > 0.05:
            print(f"[SAHI NMS Warning] Boundary merge rate is high ({(boundary_case_count/total_boundary_detections)*100:.1f}%). Consider increasing sahi_overlap_ratio in GUI configurations.")

        # Compute how many extra detections were contributed by SAHI
        # Extra = (final targets in frame) - (original targets found in full frame)
        extra_detections = max(0, len(keep_target_boxes) - target_detected_count)
        
        # Build final box collection
        final_boxes = []
        for b in combined_boxes:
            final_boxes.append(MockBox(b[:4], b[4], b[5]))
        for b in keep_target_boxes:
            final_boxes.append(MockBox(b[:4], b[4], b[5]))
            
        overhead_ms = (time.time() - t_start) * 1000.0
        return MockResults(final_boxes, model.names), tile_count, extra_detections, overhead_ms
