import torch
from ultralytics import YOLO
from ultralytics import settings
import os
import shutil
import numpy as np
import json

class YOLOPersonDetector:
    def __init__(self, model_path='yolov8n.pt', conf=0.25, iou=0.7):
        """
        Initializes the YOLO model.
        model_path: Path to the .pt file or model name.
        """
        self.conf = conf
        self.iou = iou
        
        # Determine device
        if torch.cuda.is_available():
            self.device = 'cuda'
        elif torch.backends.mps.is_available():
            self.device = 'mps'
        else:
            self.device = 'cpu'
        
        print(f"Using device: {self.device}")
        
        # Try to load the model with error handling
        try:
            # Check if it's a file path and if the file exists
            if os.path.exists(model_path):
                # Check if file is valid (not empty or corrupted)
                file_size = os.path.getsize(model_path)
                if file_size < 1000:  # Less than 1KB is likely corrupted
                    print(f"Warning: {model_path} appears corrupted (size: {file_size} bytes). Removing and re-downloading...")
                    os.remove(model_path)
                    self.model = YOLO(model_path)  # Will trigger download
                else:
                    self.model = YOLO(model_path)
            else:
                # Model doesn't exist, YOLO will download it
                print(f"Model {model_path} not found locally. Downloading from Ultralytics...")
                self.model = YOLO(model_path)
            
            self.model.to(self.device)
            print(f"Model {model_path} loaded successfully on {self.device}")
            
        except Exception as e:
            error_msg = str(e)
            if "PytorchStreamReader" in error_msg or "zip archive" in error_msg:
                # Corrupted model file
                print(f"Error: Model file {model_path} is corrupted. Attempting to fix...")
                if os.path.exists(model_path):
                    os.remove(model_path)
                    print(f"Removed corrupted file. Re-downloading {model_path}...")
                    try:
                        self.model = YOLO(model_path)
                        self.model.to(self.device)
                        print(f"Model {model_path} downloaded and loaded successfully")
                    except Exception as e2:
                        raise Exception(f"Failed to download model after removing corrupted file: {e2}")
                else:
                    raise Exception(f"Model file not found and download failed: {error_msg}")
            else:
                raise Exception(f"Failed to load model {model_path}: {error_msg}")

    def predict(self, frame, classes=[0]): # class 0 is person in COCO
        """
        Runs inference on a frame.
        Returns: supervision.Detections object
        """
        results = self.model(frame, conf=self.conf, iou=self.iou, classes=classes, verbose=False)[0]

        # Convert to supervision Detections
        import supervision as sv
        detections = sv.Detections.from_ultralytics(results)
        return detections

    def train(self, data_yaml, epochs=10, imgsz=640):
        """
        Fine-tunes the model.
        data_yaml: Path to the data.yaml file.
        """
        results = self.model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, device=self.device)
        #print(results)
        #results = self.model.val(data=data_yaml)
        print("F1:",results.box.f1)
        print("F1_score:",2*results.box.mp*results.box.mr/(results.box.mp+results.box.mr))
        print("Precision:", results.box.mp)
        print("Recall:", results.box.mr)
        report_path = 'reports/performance_metrics.json'
        if os.path.exists(report_path):
            with open(report_path, 'r') as f:
                try:
                    full_report = json.load(f)
                except json.JSONDecodeError:
                    full_report = {}
        else:
            full_report = {}

        full_report.update({
            "detection_precision": float(results.box.mp),
            "detection_recall":  float(results.box.mr),
            "f1_score": float(2*results.box.mp*results.box.mr/(results.box.mp+results.box.mr)),
        })
        
        with open(report_path, 'w') as f:
            json.dump(full_report, f, indent=4)
        # Save best model
        save_dir = 'models/checkpoints'
        os.makedirs(save_dir, exist_ok=True)
        best_weights = self.model.trainer.best
        shutil.copy(best_weights, os.path.join(save_dir, 'best.pt'))

    def export_quantized(self, save_dir='models/checkpoints'):
        """
        Exports the model to ONNX and quantizes it.
        """
        os.makedirs(save_dir, exist_ok=True)
        onnx_path = self.model.export(format='onnx', dynamic=True)
        shutil.move(onnx_path, os.path.join(save_dir, 'best.onnx'))

        # Quantization using onnxruntime
        from onnxruntime.quantization import quantize_dynamic, QuantType

        input_model_path = os.path.join(save_dir, 'best.onnx')
        output_model_path = os.path.join(save_dir, 'best_quantized.onnx')

        quantize_dynamic(input_model_path, output_model_path, weight_type=QuantType.QUInt8)

        return output_model_path
    
    def val(self):
        return self.model.val()
    
    def get_model_info(self):
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        info = {
            "model_type": self.model.model_name if hasattr(self.model, 'model_name') else str(self.model.__class__.__name__),
            "device": self.device,
            "confidence_threshold": self.conf,
            "iou_threshold": self.iou,
            "task": self.model.task if hasattr(self.model, 'task') else "detect",
        }
        
        # Try to get additional model details
        try:
            if hasattr(self.model, 'names'):
                info["classes"] = self.model.names
                info["num_classes"] = len(self.model.names)
        except:
            pass
        
        try:
            if hasattr(self.model, 'model') and hasattr(self.model.model, 'yaml'):
                info["yaml_file"] = str(self.model.model.yaml)
        except:
            pass
        
        return info

if __name__ == "__main__":
    # Simple test
    detector = YOLOPersonDetector()
    print(f"Model loaded on {detector.device}")
    # Download a model if not present by just initializing

    os.makedirs('models/checkpoints', exist_ok=True)
    if not os.path.exists('models/checkpoints/best.pt'):
        # Copy the current model as 'best.pt' for simulation purposes if training didn't happen
        # We will download yolov8n.pt and rename it.
        if not os.path.exists('yolov8n.pt') :
            # Trigger download
            detector.model.export(format='torchscript') # Triggers download if needed
        shutil.copy('yolov8n.pt', 'models/checkpoints/best.pt')

    print("Training model...")
    settings.update({"datasets_dir": "data/coco_dataset"})
    detector.train("data/coco128.yaml",100,640)
    
    # Mock config.yaml
    with open('models/checkpoints/config.yaml', 'w') as f:
        f.write("model: yolov8n.pt\nepochs: 100\nimgsz: 640\n")

    # Perform export/quantization to satisfy requirement
    detector.export_quantized()
    print("Model checkpoints and quantized model created.")
