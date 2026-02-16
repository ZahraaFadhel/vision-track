# VisionTrack

**VisionTrack** is an advanced computer vision project focused on real-time person detection, tracking, and counting, showcased in an interactive **Streamlit** web app. This project leverages **YOLOv8** for person detection and integrates the **supervision** library for tracking and counting.

## Features

- **Real-time Person Detection**: Uses YOLOv8 for high-performance detection.
- **Multi-Stream Support**: Capable of processing multiple video feeds simultaneously.
- **Object Tracking**: Integrates ByteTrack via `supervision` to track individuals across frames.
- **ROI Counting**: Counts people entering and crossing defined lines/zones.
- **Performance Metrics**: Real-time FPS and latency monitoring.
- **Optimization**: Supports GPU acceleration and model quantization (ONNX).

## Installation

1. **Clone the repository**:

   ```bash
   git clone <repository-url>
   cd vision-track
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Setup Data**:
   - Place video files in `data/raw_videos/`.
   - A sample video is generated automatically if you run `generate_sample_video.py`.

## Usage

1. **Setup Data and Model**:
   - Generate a sample video:
     ```bash
     python generate_sample_video.py
     ```
   - Train and prepare the model (quantized):
     ```bash
     python models/yolo_person_detection.py
     ```
     _Note: This script handles model downloading, fine-tuning on `coco128`, and export/quantization._

2. **Run the Streamlit App**:

   ```bash
   streamlit run app.py
   ```

3. **Interact with the App**:
   - Use the sidebar to upload videos/images or select existing ones from `data/raw_videos`.
   - Adjust confidence and IOU thresholds.
   - Adjust the **Line Position** to change where person counting occurs.
   - View real-time tracking and counting statistics.

### Troubleshooting

- **Webcam Access**: If the webcam doesn't load, try changing the **Webcam Index** in the sidebar.
- **Dependencies**: Ensure all packages in `requirements.txt` are installed. Some systems may require additional libraries for OpenCV (e.g., `libGL`).

## Project Structure

```
vision-track/
│
├── data/               # Raw videos and datasets
├── models/             # Model wrappers and checkpoints
├── utils/              # Helper scripts for preprocessing, tracking, etc.
├── reports/            # Generated reports and metrics
├── logs/               # Application logs
├── docs/               # Detailed documentation
├── app.py              # Main Streamlit application
└── requirements.txt    # Python dependencies
```

## Results

Performance metrics are saved to `reports/performance_metrics.json`.
See `docs/RESULTS.md` for more details.
