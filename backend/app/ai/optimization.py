import os
import torch
import torch.nn.utils.prune as prune
from ultralytics import YOLO

class TrafficModelOptimizer:
    def __init__(self, model_path: str = "yolov8m.pt"):
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def apply_weight_pruning(self, amount: float = 0.2) -> str:
        """
        Applies PyTorch unstructured L1 weight pruning to standard convolutional layers
        to reduce unnecessary weights and improve speed / memory efficiency.
        """
        print(f"[Optimizer] Applying L1 unstructured pruning (amount={amount}) to model: {self.model_path}")
        model = YOLO(self.model_path)
        pytorch_model = model.model
        
        pruned_layers = 0
        for name, module in pytorch_model.named_modules():
            # Apply pruning to 2D Convolutional layers
            if isinstance(module, torch.nn.Conv2d):
                prune.l1_unstructured(module, name='weight', amount=amount)
                # Remove pruning reparameterization to make the pruning permanent
                prune.remove(module, 'weight')
                pruned_layers += 1
                
        # Save pruned model locally
        base, ext = os.path.splitext(self.model_path)
        pruned_path = f"{base}_pruned{ext}"
        torch.save(pytorch_model.state_dict(), pruned_path)
        print(f"[Optimizer SUCCESS] Pruned {pruned_layers} Conv2d layers. Saved pruned model to: {pruned_path}")
        return pruned_path

    def apply_quantization_fp16(self) -> str:
        """
        Applies Mixed Precision Quantization (converting weights from FP32 to FP16)
        to reduce model disk size by 50% and double inference throughput on Tensor Cores.
        """
        print(f"[Optimizer] Quantizing model weights (FP32 -> FP16) for: {self.model_path}")
        model = YOLO(self.model_path)
        pytorch_model = model.model
        
        # Cast weights to half precision
        pytorch_model.half()
        
        base, ext = os.path.splitext(self.model_path)
        quantized_path = f"{base}_fp16{ext}"
        torch.save(pytorch_model.state_dict(), quantized_path)
        print(f"[Optimizer SUCCESS] Mixed precision FP16 conversion complete. Saved to: {quantized_path}")
        return quantized_path

    def export_to_onnx(self, imgsz: int = 640) -> str:
        """
        Exports the PyTorch YOLO model to highly compatible ONNX format,
        unlocking platform-agnostic hardware acceleration (CPU/GPU/NPUs).
        """
        print(f"[Optimizer] Exporting model to ONNX format (resolution={imgsz}x{imgsz})...")
        model = YOLO(self.model_path)
        # Export model using YOLO's built-in exporter
        onnx_path = model.export(format="onnx", imgsz=imgsz, dynamic=True)
        print(f"[Optimizer SUCCESS] Model successfully exported to ONNX format: {onnx_path}")
        return onnx_path

    def export_to_torchscript(self, imgsz: int = 640) -> str:
        """
        Exports the YOLO model to TorchScript format for C++ embedding and standalone execution.
        """
        print(f"[Optimizer] Exporting model to TorchScript format...")
        model = YOLO(self.model_path)
        ts_path = model.export(format="torchscript", imgsz=imgsz)
        print(f"[Optimizer SUCCESS] Model successfully exported to TorchScript format: {ts_path}")
        return ts_path

    def export_to_engine(self, imgsz: int = 640) -> str:
        """
        Exports the YOLO model to NVIDIA TensorRT engine format for maximum hardware acceleration
        on RTX/CUDA GPUs using Tensor Cores.
        """
        print(f"[Optimizer] Exporting model to TensorRT engine format (RTX/CUDA optimized)...")
        model = YOLO(self.model_path)
        engine_path = model.export(format="engine", imgsz=imgsz, half=True)
        print(f"[Optimizer SUCCESS] Model successfully exported to TensorRT engine: {engine_path}")
        return engine_path

    def run_onnx_inference(self, onnx_model_path: str, frame):
        """
        Executes highly optimized inference using ONNX Runtime (if installed),
        leveraging CPU/GPU execution providers dynamically.
        """
        try:
            import onnxruntime as ort
            import numpy as np
            import cv2
            
            # Setup session options for optimal performance
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = 4
            
            # Prefer CUDAExecutionProvider for RTX GPUs with Tensor Cores, fall back to CPU
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            session = ort.InferenceSession(onnx_model_path, sess_options=opts, providers=providers)
            
            # Preprocess frame
            input_name = session.get_inputs()[0].name
            h, w = frame.shape[:2]
            resized = cv2.resize(frame, (640, 640))
            input_data = np.transpose(resized, (2, 0, 1)).astype(np.float32) / 255.0
            input_data = np.expand_dims(input_data, axis=0)
            
            # Run inference
            outputs = session.run(None, {input_name: input_data})
            return outputs
        except ImportError:
            print("[ONNX Runtime Warning] onnxruntime not installed. Falling back to PyTorch.")
            return None
        except Exception as e:
            print(f"[ONNX Inference Error] ONNX Runtime execution failed: {e}")
            return None
