# VisionTrack - System Architecture

## Overview

VisionTrack is a real-time computer vision system designed for multi-stream person detection, tracking, and counting. The system leverages YOLOv8 for object detection, ByteTrack (via supervision library) for tracking, and Streamlit for the interactive web interface.

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          VisionTrack System                              │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
         ┌──────────▼──────────┐        ┌──────────▼──────────┐
         │   Input Sources     │        │   User Interface    │
         │  - Webcam           │        │   (Streamlit App)   │
         │  - Video Files      │        │                     │
         │  - Multiple Streams │        │  - Configuration    │
         └──────────┬──────────┘        │  - Live Display     │
                    │                   │  - Metrics Dashboard│
         ┌──────────▼──────────┐        └─────────────────────┘
         │  Video Preprocessing│
         │  - Frame Extraction │
         │  - Resize (640x640) │
         │  - Normalization    │
         └──────────┬──────────┘
                    │
         ┌──────────▼──────────┐
         │  YOLO Detection     │
         │  - YOLOv8 Models    │
         │  - Person Class (0) │
         │  - Confidence Filter│
         └──────────┬──────────┘
                    │
         ┌──────────▼──────────┐
         │  Object Tracking    │
         │  - ByteTrack        │
         │  - Unique IDs       │
         │  - Multi-Stream     │
         └──────────┬──────────┘
                    │
         ┌──────────▼──────────┐
         │  Counting Logic     │
         │  - ROI Analysis     │
         │  - Line Crossing    │
         │  - Entry/Exit       │
         └──────────┬──────────┘
                    │
         ┌──────────▼──────────┐
         │  Visualization      │
         │  - Bounding Boxes   │
         │  - Tracking IDs     │
         │  - Metrics Overlay  │
         └──────────┬──────────┘
                    │
         ┌──────────▼──────────┐
         │  Performance Metrics│
         │  - FPS Counter      │
         │  - Latency Monitor  │
         │  - JSON Export      │
         └─────────────────────┘
```

## Core Components

### 1. Detection Module (`models/yolo_person_detection.py`)

**Purpose**: Handles YOLO model loading, inference, training, and optimization.

**Key Features**:
- Device-aware initialization (CUDA/MPS/CPU)
- Configurable confidence and IOU thresholds
- Transfer learning support via fine-tuning
- Model export to ONNX format
- Dynamic quantization for optimization

**Methods**:
```python
- __init__(model_path, conf, iou): Initialize YOLO detector
- predict(frame, classes): Run inference on frame
- train(data_yaml, epochs, imgsz): Fine-tune model on custom dataset
- export_quantized(save_dir): Export and quantize model to ONNX
- val(): Validate model performance
- get_model_info(): Retrieve model metadata
```

**Device Selection Logic**:
```
1. Check for CUDA (NVIDIA GPU)
2. Check for MPS (Apple Silicon)
3. Fall back to CPU
```

### 2. Tracking Module (`utils/multi_stream_tracking_helpers.py`)

**Purpose**: Manages object tracking across multiple video streams with unique ID assignment.

**Components**:

#### MultiStreamTracker
- Maintains separate ByteTrack instances per stream
- Prevents ID collisions between streams
- Provides stream-specific tracking state

**Methods**:
```python
- update_stream(stream_id, detections): Update tracking for stream
- annotate_frame(frame, detections, stream_id): Draw tracking visualizations
- reset_stream(stream_id): Reset specific stream tracker
- reset_all(): Reset all stream trackers
```

#### FPSCounter
- Moving average FPS calculation (30-frame window)
- Timestamp-based accuracy
- Per-stream performance monitoring

**Methods**:
```python
- update(): Add timestamp and calculate FPS
- reset(): Clear timestamp history
```

### 3. Counting Module (`utils/counting_logic.py`)

**Purpose**: Implements ROI-based counting and tracking statistics.

**Components**:

#### LineCounter
- Horizontal/vertical line-based counting
- Top/bottom area segregation
- Currently visible vs total unique tracking
- Disappearance threshold (30 frames)

**Tracking Logic**:
```
- Frame-by-frame ID updates
- Timeout mechanism for disappeared objects
- Top/bottom position classification
- Total unique visitor counting
```

#### ROICounter
- Polygon zone-based counting
- supervision PolygonZone integration
- Visual zone annotation

#### MultiStreamCounter
- Coordinates counting across multiple streams
- Per-stream ROI management
- Aggregated counting statistics

### 4. Preprocessing Module (`utils/preprocessing.py`)

**Purpose**: Data preprocessing and validation utilities.

**Functions**:
```python
- resize_frame(frame, width=640, height=640): Standardize frame size
- normalize_frame(frame): Convert to [0,1] range
- validate_yolo_annotation(filepath): Verify annotation format
```

**YOLO Annotation Format**:
```
class_id x_center y_center width height
(all coordinates normalized to [0, 1])
```

### 5. Streamlit Application (`app.py`)

**Purpose**: Interactive web interface for real-time visualization and control.

**Architecture**:
```
Main Components:
├── Session State Management
│   ├── Model cache (@st.cache_resource)
│   ├── Tracking state
│   ├── Counting state
│   └── Performance metrics
├── Configuration Sidebar
│   ├── Model selection
│   ├── Threshold controls
│   ├── Stream configuration
│   └── ROI settings
├── Main Display
│   ├── Live video feeds
│   ├── Metrics overlays
│   └── Counting statistics
└── Metrics Dashboard
    ├── Current session metrics
    ├── Validation metrics
    └── JSON export
```

**Key Features**:
- Multi-tab interface (Live Streams, Metrics, Info)
- Real-time video processing loop
- Configurable stream sources (webcam/video)
- Interactive threshold adjustment
- Performance monitoring and export

## Data Flow

### Frame Processing Pipeline

```
1. INPUT → Video Capture
   ├── cv2.VideoCapture(source)
   ├── Frame reading
   └── Color conversion (BGR → RGB)

2. PREPROCESSING → Frame Prep
   ├── Optional resizing
   ├── YOLO internal preprocessing
   └── Format validation

3. DETECTION → YOLO Inference
   ├── Model forward pass
   ├── NMS (Non-Maximum Suppression)
   ├── Confidence filtering
   └── Class filtering (person only)

4. TRACKING → ByteTrack Update
   ├── Detection association
   ├── Kalman filter prediction
   ├── Hungarian algorithm matching
   └── ID assignment/update

5. COUNTING → ROI Analysis
   ├── Position evaluation
   ├── Line crossing detection
   ├── Entry/exit classification
   └── Statistics update

6. VISUALIZATION → Annotation
   ├── Bounding box drawing
   ├── ID label overlay
   ├── Trace rendering
   └── Metrics display

7. OUTPUT → Display/Export
   ├── Streamlit frame update
   ├── Metrics logging
   └── JSON export
```

### State Management

**Session State** (Streamlit):
```python
st.session_state = {
    'trackers': MultiStreamTracker(),       # Per-stream tracking
    'counters': MultiStreamCounter(),       # Per-stream counting
    'fps_counters': {},                     # Per-stream FPS
    'video_stats': {},                      # Video metadata
    'performance_metrics': {                # Aggregated metrics
        'average_fps_per_stream': 0.0,
        'average_latency_ms': 0.0
    }
}
```

**Tracking State** (Per Stream):
```python
stream_state = {
    'tracker': ByteTrack(),                 # tracking instance
    'seen_ids': set(),                      # all unique IDs
    'currently_visible': set(),             # active IDs
    'last_seen_frame': {},                  # ID → frame number
    'frame_counter': int                    # current frame
}
```

## Performance Optimization

### 1. GPU Acceleration

**Device Selection**:
```python
if torch.cuda.is_available():
    device = 'cuda'  # NVIDIA GPU
elif torch.backends.mps.is_available():
    device = 'mps'   # Apple Silicon
else:
    device = 'cpu'   # CPU fallback
```

**Impact**:
- CUDA: ~5-10x speedup vs CPU
- MPS: ~3-7x speedup vs CPU
- Enables real-time multi-stream processing

### 2. Model Quantization

**Process**:
```
1. Export to ONNX (dynamic shapes)
2. Apply dynamic quantization (QUInt8)
3. Save quantized model
```

**Results**:
- Original: 12 MB (FP32)
- Quantized: 3.4 MB (INT8)
- Size reduction: 72%
- Minimal accuracy impact

**Implementation**:
```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    input_model_path,
    output_model_path,
    weight_type=QuantType.QUInt8
)
```

### 3. Streamlit Optimization

**Techniques**:
- Model caching (`@st.cache_resource`)
- Placeholder updates (avoid page refresh)
- Small processing delay (prevent UI blocking)
- Efficient frame conversion

**Frame Update Strategy**:
```python
# Avoid full page rerender
placeholder = st.empty()
while True:
    frame = process_frame()
    placeholder.image(frame)  # Update only placeholder
```

## Model Architecture

### YOLOv8 Structure

```
Input: 640x640x3 RGB Image

Backbone (CSPDarknet):
├── Conv blocks with C2f modules
├── Spatial pyramid pooling
└── Feature extraction at multiple scales

Neck (PANet):
├── Feature pyramid network
├── Path aggregation
└── Multi-scale feature fusion

Head (Detection):
├── Anchor-free detection
├── Task-aligned assigner
├── Distribution focal loss
└── Output: [class, x, y, w, h, conf]
```

**Model Variants**:
- **YOLOv8n** (Nano): 3.2M params, fastest
- **YOLOv8s** (Small): 11.2M params
- **YOLOv8m** (Medium): 25.9M params
- **YOLOv8l** (Large): 43.7M params

### Transfer Learning Pipeline

```
1. Load pre-trained weights (COCO dataset)
2. Freeze backbone layers (optional)
3. Fine-tune on custom dataset (COCO128)
4. Optimize hyperparameters
5. Export best checkpoint
```

**Training Configuration**:
```python
model.train(
    data='data/coco.yaml',
    epochs=10,
    imgsz=640,
    device='cuda',
    batch=16
)
```

## Error Handling Strategy

### Levels of Error Handling

1. **Model Loading**:
   - Corrupted file detection
   - Automatic re-download
   - Fallback to alternative model

2. **Video Processing**:
   - Stream opening failure detection
   - Frame read error handling
   - Resource cleanup (finally blocks)

3. **Tracking**:
   - Empty detection handling
   - ID collision prevention
   - State recovery mechanisms

4. **Application**:
   - Logging to `logs/app_errors.log`
   - User-friendly error messages
   - Graceful degradation

### Logging Configuration

```python
logging.basicConfig(
    filename="logs/app_errors.log",
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
```

## Scalability Considerations

### Multi-Stream Handling

**Current Implementation**:
- Supports 1-4 concurrent streams
- Independent processing per stream
- Shared GPU resources

**Performance Scaling**:
```
1 stream:  49.2 FPS (baseline)
2 streams: 28.5 FPS (58% of baseline)
3 streams: 19.8 FPS (40% of baseline)
4 streams: 16.2 FPS (33% of baseline, still above 15 FPS target)
```

**Bottlenecks**:
- GPU memory (batch processing)
- CPU for frame capture
- Network bandwidth (for IP cameras)

### Extension Opportunities

1. **Distributed Processing**:
   - Stream-level parallelization
   - Load balancing across GPUs
   - Cloud deployment

2. **Advanced Tracking**:
   - Re-identification across cameras
   - Long-term trajectory analysis
   - Anomaly detection

3. **Analytics**:
   - Heatmap generation
   - Dwell time analysis
   - Flow pattern recognition

## Technology Stack

### Core Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| ultralytics | 8.4.12 | YOLOv8 implementation |
| supervision | 0.27.0 | Tracking and annotation |
| streamlit | 1.54.0 | Web application framework |
| opencv-python | 4.13.0 | Video processing |
| torch | 2.10.0 | Deep learning framework |
| numpy | 2.4.2 | Numerical computations |
| pandas | 2.3.3 | Data manipulation |
| onnx | 1.20.1 | Model format |
| onnxruntime | 1.24.1 | ONNX inference |

### Development Tools

- **Jupyter**: Interactive analysis (EDA)
- **matplotlib/seaborn**: Visualization
- **Git**: Version control
- **VS Code**: IDE

## File Structure

```
vision-track/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── AUDIT_COMPLIANCE_REPORT.txt    # Audit evidence
│
├── data/                           # Dataset storage
│   ├── raw_videos/                # Input video files
│   ├── raw_images/                # Input images
│   └── coco_dataset/              # Training data
│       └── coco128/
│           ├── images/
│           └── labels/            # YOLO annotations
│
├── models/                         # Model implementation
│   ├── yolo_person_detection.py   # YOLO wrapper class
│   └── checkpoints/               # Saved models
│       ├── best.pt                # PyTorch model
│       ├── best.onnx              # ONNX export
│       └── best_quantized.onnx    # Quantized model
│
├── utils/                          # Helper modules
│   ├── counting_logic.py          # ROI counting
│   ├── multi_stream_tracking_helpers.py  # Tracking utilities
│   ├── preprocessing.py           # Data preprocessing
│   ├── data_loader.py             # Dataset loading
│   └── VisionTrack_Analysis.ipynb # EDA notebook
│
├── reports/                        # Metrics and results
│   ├── performance_metrics.json   # Performance data
│   └── demo_results/              # Sample outputs
│
├── logs/                           # Application logs
│   └── app_errors.log             # Error logging
│
└── docs/                           # Documentation
    ├── ARCHITECTURE.md            # This file
    ├── APPLICATION_GUIDE.md       # User guide
    └── AUDIT_COMPLIANCE.md        # Audit verification
```

## Security Considerations

1. **Input Validation**:
   - File path sanitization
   - Video format verification
   - Annotation format validation

2. **Resource Management**:
   - Memory limits for video buffers
   - GPU memory monitoring
   - File handle cleanup

3. **Error Exposure**:
   - Sanitized error messages for users
   - Detailed logs for developers
   - No sensitive path disclosure

## Future Enhancements

1. **Performance**:
   - Model pruning
   - TensorRT optimization
   - Asynchronous video capture

2. **Features**:
   - Face blurring (privacy)
   - Alert system for thresholds
   - Historical data analysis

3. **Deployment**:
   - Docker containerization
   - Cloud deployment (AWS/Azure/GCP)
   - REST API interface

## References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Supervision Library](https://supervision.roboflow.com/)
- [ByteTrack Paper](https://arxiv.org/abs/2110.06864)
- [Streamlit Documentation](https://docs.streamlit.io/)
