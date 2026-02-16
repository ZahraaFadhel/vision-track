# Architecture

## System Design

The VisionTrack system is designed as a modular pipeline handling video ingestion, processing, and visualization.

```mermaid
graph TD
    A[Video Sources] --> B[Stream Handler];
    B --> C[Preprocessing];
    C --> D[YOLOv8 Detection];
    D --> E[Supervision Tracker];
    E --> F[Counting Logic];
    F --> G[Annotator];
    G --> H[Streamlit UI];

    subgraph Optimization
    D -.-> I[GPU Acceleration];
    D -.-> J[Quantization (ONNX)];
    end

    subgraph Monitoring
    H --> K[FPS/Latency Metrics];
    K --> L[Performance Report];
    end
```

## Components

1. **Stream Handler**: Manages threaded video reading to ensure the UI remains responsive.
2. **YOLO Detector**: Wraps Ultralytics YOLOv8, handling inference on CPU/GPU.
3. **Tracker**: Uses ByteTrack (via Supervision) to associate detections across frames.
4. **Counter**: Tracks line crossings or ROI entries/exits.
5. **UI**: Streamlit provides the frontend for configuration and visualization.
