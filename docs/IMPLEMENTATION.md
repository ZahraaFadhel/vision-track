# Implementation Details

## Model: YOLOv8
We utilize YOLOv8n (Nano) for its balance of speed and accuracy.
- **Location**: `models/yolo_person_detection.py`
- **Class**: `YOLOPersonDetector`
- **Optimization**: The model checks for CUDA availability. It also supports export to ONNX format with dynamic quantization to INT8.

## Tracking: Supervision
We use `supervision` for:
- **ByteTrack**: A robust multi-object tracking algorithm.
- **Annotation**: Drawing bounding boxes, labels, and traces.
- **Counting**: `LineZone` and `PolygonZone` (simplified to LineZone in the demo app).

## Multi-Stream Handling
To prevent the Streamlit app from freezing while processing heavy video frames, we use `utils/multi_stream_tracking_helpers.py`:
- **StreamHandler**: A threaded class that reads frames into a queue. The main app loop reads from this queue (most recent frame) to maintain real-time performance, dropping older frames if processing lags.

## Data Flow
1. `StreamHandler` captures frame.
2. `app.py` resizes frame to 640x480.
3. `YOLOPersonDetector` predicts bounding boxes.
4. `ByteTrack` assigns IDs.
5. `LineCounter` updates counts based on vector crossing.
6. `Annotator` draws overlays.
7. `st.image` renders the result.
