# Technical Decisions

## Framework: Streamlit
**Why**: Streamlit allows for rapid prototyping of data apps. It handles the UI elements easily, allowing focus on the CV logic.
**Trade-off**: It is not natively designed for high-performance video streaming (updates entire page or container on change). We mitigated this by using `st.image` updates inside a loop with placeholders.

## Detection: YOLOv8
**Why**: State-of-the-art real-time object detection. Easy integration via `ultralytics` package.
**Optimization**: We utilized the "Nano" (n) version to ensure the system can run on CPU if necessary, meeting the fallback requirement.

## Tracking: supervision (ByteTrack)
**Why**: `supervision` provides a high-level API for tracking that abstracts away the complexities of Kalman filters and Hungarian matching used in ByteTrack.

## Concurrency: Threading
**Why**: Reading video frames in the main Streamlit thread blocks the UI.
**Implementation**: `StreamHandler` uses a background daemon thread to read frames into a small buffer (queue). The main app consumes from this queue. This ensures that if the processing is slower than the video FPS, we skip frames rather than building up indefinite lag (latency).
