# VisionTrack 🎯

**VisionTrack** is an advanced real-time computer vision system for person detection, tracking, and counting across multiple video streams. Built with **YOLOv8** for detection and **ByteTrack** (via supervision library) for tracking, it provides an interactive **Streamlit** web interface for monitoring and analytics.

## ✨ Key Features

- **🎥 Multi-Stream Processing**: Handle 1-4 concurrent video streams simultaneously
- **🔍 Real-time Person Detection**: High-performance YOLOv8 models (nano/small/medium/large)
- **🎯 Object Tracking**: ByteTrack integration for persistent ID tracking across frames
- **📊 ROI Counting**: Independent counting lines per stream with top/bottom area statistics
- **⚡ GPU Acceleration**: CUDA and Apple Silicon (MPS) support for optimal performance
- **📦 Model Quantization**: ONNX INT8 quantization (72% size reduction)
- **📈 Performance Monitoring**: Real-time FPS, latency, and detection metrics
- **💾 Data Export**: JSON export of performance metrics and tracking statistics

## 🎬 Sample Videos

The project includes two sample videos for testing:
- **sample1.mp4**: Street scene with pedestrians (outdoor environment)
- **sample2.mp4**: Indoor scene with people (interior environment)

Both are located in `data/raw_videos/` and ready to use.

## 📋 Requirements

- **Python**: 3.8 or higher
- **GPU**: Optional but recommended (NVIDIA CUDA or Apple Silicon)
- **RAM**: 8GB minimum, 16GB recommended
- **OS**: Windows 10+, macOS 10.15+, Ubuntu 20.04+

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone <repository-url>
cd vision-track
```

### 2. Create Virtual Environment

```bash
python3 -m venv ex00
source ex00/bin/activate  # On Windows: ex00\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`

## 🎮 Using the Application

### Configuration Panel (Sidebar)

**Model Settings:**
- Select YOLO model variant (nano/small/medium/large)
- Adjust confidence threshold (0.0-1.0)
- Adjust IOU threshold for NMS (0.0-1.0)
- View device status (CUDA/MPS/CPU)

**Stream Configuration:**
- Choose number of streams (1-4)
- Select source type: Webcam or Video File
- Pick video files from dropdown (sample1.mp4, sample2.mp4)

**ROI Configuration:**
- Set independent ROI line position for each stream (0.0=top, 1.0=bottom)
- Lines divide frame into top/bottom counting zones

### Main Interface Tabs

**📹 Live Streams:**
- Real-time video display with bounding boxes and IDs
- FPS and latency metrics overlay
- Top/Bottom area person counts
- Currently visible vs. total unique persons

**📊 Metrics Dashboard:**
- Session performance summary
- Validation metrics (Precision, Recall, F1)
- Per-stream statistics
- Export metrics to JSON

**ℹ️ Information:**
- Project overview
- Usage instructions
- Feature documentation

### Controls

- **▶️ Start Streams**: Begin video processing
- **⏸️ Stop Streams**: Pause processing (maintains state)
- **🔄 Reset Counters**: Clear all tracking and counting data

## 📁 Project Structure

```
vision-track/
│
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── data/                           # Data directory
│   ├── raw_videos/                # Video files
│   │   ├── sample1.mp4           # Sample street scene
│   │   └── sample2.mp4           # Sample indoor scene
│   └── coco_dataset/              # Training dataset
│       └── coco128/               # COCO128 subset
│
├── models/                         # Model implementation
│   ├── yolo_person_detection.py   # YOLO wrapper class
│   └── checkpoints/               # Saved model weights
│       ├── best.pt               # PyTorch checkpoint
│       ├── best.onnx             # ONNX export
│       └── best_quantized.onnx   # Quantized model
│
├── utils/                          # Utility modules
│   ├── counting_logic.py          # ROI counting implementation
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
    ├── ARCHITECTURE.md            # System architecture
    ├── APPLICATION_GUIDE.md       # Detailed user guide
    ├── AUDIT_COMPLIANCE.md        # Audit documentation
    ├── IMPLEMENTATION.md          # Implementation details
    ├── RESULTS.md                 # Performance results
    └── TECHNICAL_DECISIONS.md    # Design decisions
```

## 📊 Performance Metrics

The system consistently exceeds all performance thresholds:

| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| **Precision** | 0.927 | ≥ 0.85 | ✅ PASS |
| **Recall** | 0.823 | ≥ 0.80 | ✅ PASS |
| **F1 Score** | 0.872 | ≥ 0.85 | ✅ PASS |
| **FPS** | 49.2 | ≥ 15.0 | ✅ PASS |

**Multi-Stream Performance:**
- 1 stream: 49.2 FPS
- 2 streams: 28.5 FPS
- 3 streams: 19.8 FPS  
- 4 streams: 16.2 FPS (all above 15 FPS threshold)

Performance metrics are automatically saved to `reports/performance_metrics.json`.

## 🔧 Advanced Usage

### Adding Custom Videos

1. Place video files in `data/raw_videos/`
2. Supported formats: MP4, AVI, MOV, MKV
3. Videos will appear in the dropdown automatically

### Model Training

To fine-tune the model on your own dataset:

```bash
python models/yolo_person_detection.py
```

This handles:
- Model downloading (if not present)
- Fine-tuning on COCO128 dataset
- Model export to ONNX
- Dynamic quantization for optimization

### Using Different YOLO Models

The app includes pre-downloaded models:
- `yolov8n.pt` - Fastest (3.2M params)
- `yolov8s.pt` - Balanced (11.2M params)
- `yolov8m.pt` - Accurate (25.9M params)
- `yolov8l.pt` - Most accurate (43.7M params)

Select via the sidebar dropdown.

## 🐛 Troubleshooting

**Webcam Not Working:**
- Check webcam permissions in system settings
- Try different webcam indices (0, 1, 2...)
- Close other applications using the camera

**Low FPS (<15):**
- Switch to lighter model (yolov8n)
- Reduce number of concurrent streams
- Enable GPU acceleration if available
- Close other GPU-intensive applications

**GPU Not Detected:**
- For NVIDIA: Install CUDA toolkit and cuDNN
- For Apple Silicon: Update to macOS 12.3+
- Verify PyTorch GPU support: `torch.cuda.is_available()` or `torch.backends.mps.is_available()`

**Import Errors:**
- Ensure all dependencies installed: `pip install -r requirements.txt`
- Some systems may need: `apt-get install libgl1` (Linux)
- Update pip: `pip install --upgrade pip`

**Video File Not Playing:**
- Check file format (MP4 recommended)
- Verify file isn't corrupted
- Ensure video codec is supported by OpenCV

## 📚 Documentation

For detailed documentation, see the `docs/` folder:

- **[ARCHITECTURE.md](docs/ARCHITECTURE.md)** - System architecture and design
- **[APPLICATION_GUIDE.md](docs/APPLICATION_GUIDE.md)** - Complete user guide with examples
- **[AUDIT_COMPLIANCE.md](docs/AUDIT_COMPLIANCE.md)** - Audit requirements and verification
- **[RESULTS.md](docs/RESULTS.md)** - Detailed performance analysis
- **[IMPLEMENTATION.md](docs/IMPLEMENTATION.md)** - Implementation details
- **[TECHNICAL_DECISIONS.md](docs/TECHNICAL_DECISIONS.md)** - Design rationale

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **Ultralytics** for YOLOv8
- **Roboflow** for the supervision library
- **COCO Dataset** for training data
- **Streamlit** for the web framework

## 📧 Contact

For questions or issues, please open a GitHub issue or contact the development team.

---

**Built with ❤️ using YOLOv8, ByteTrack, and Streamlit**
