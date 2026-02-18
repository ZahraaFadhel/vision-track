# VisionTrack - Application Guide

## Overview

VisionTrack is an interactive web application for real-time person detection, tracking, and counting across multiple video streams. Built with Streamlit, it provides an intuitive interface for configuring models, processing video feeds, and analyzing tracking metrics.

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd vision-track

# Create virtual environment
python3 -m venv ex00
source ex00/bin/activate  # On Windows: ex00\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Launch Application

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`.

## Application Interface

### Main Layout

The application consists of three main tabs:

1. **📹 Live Streams** - Real-time video processing and visualization
2. **📊 Metrics Dashboard** - Performance statistics and analytics
3. **ℹ️ Information** - Project details and instructions

## Configuration Panel

Located in the left sidebar, provides comprehensive control over the detection and tracking system.

### Model Selection

**Model Options**:
- `yolov8n.pt` - **Nano** model (fastest, lowest memory)
- `yolov8s.pt` - **Small** model (balanced)
- `yolov8m.pt` - **Medium** model (high accuracy)
- `yolov8l.pt` - **Large** model (best accuracy, slower)

**Performance Characteristics**:
```
┌────────┬─────────┬──────────┬─────────┐
│ Model  │ Size    │ Speed    │ mAP     │
├────────┼─────────┼──────────┼─────────┤
│ Nano   │ 3.2MB   │ Fastest  │ 37.3    │
│ Small  │ 11.2MB  │ Fast     │ 44.9    │
│ Medium │ 25.9MB  │ Moderate │ 50.2    │
│ Large  │ 43.7MB  │ Slow     │ 52.9    │
└────────┴─────────┴──────────┴─────────┘
```

**Selection Guidelines**:
- **Real-time applications**: Use Nano or Small
- **High accuracy needs**: Use Medium or Large
- **Multiple streams**: Prefer lighter models (Nano/Small)
- **Single stream + GPU**: Any model works well

### Detection Parameters

#### Confidence Threshold
- **Range**: 0.0 - 1.0
- **Default**: 0.25
- **Purpose**: Minimum confidence score for detections
- **Effect**:
  - Lower values: More detections, more false positives
  - Higher values: Fewer detections, fewer false positives
- **Recommended**: 0.20-0.35 for real-world scenarios

#### IOU Threshold
- **Range**: 0.0 - 1.0
- **Default**: 0.45
- **Purpose**: Non-Maximum Suppression overlap tolerance
- **Effect**:
  - Lower values: More aggressive NMS, fewer overlapping boxes
  - Higher values: More lenient NMS, may retain overlaps
- **Recommended**: 0.40-0.50 for person detection

### Stream Configuration

#### Number of Streams
- **Range**: 1-4 concurrent streams
- **Default**: 1
- **Considerations**:
  - More streams = lower FPS per stream
  - GPU memory usage scales linearly
  - Recommended: 2-3 streams for balanced performance

#### Source Selection (Per Stream)

**Webcam Mode**:
- Uses default system camera
- Real-time capture
- No file browsing needed

**Video File Mode**:
- Upload custom video files
- Supports: MP4, AVI, MOV, MKV
- Loops automatically when video ends

**Source Configuration Example**:
```
Stream 1: Webcam
Stream 2: upload_video_1.mp4
Stream 3: upload_video_2.mp4
Stream 4: Webcam
```

### ROI Configuration

**Region of Interest (ROI)** defines counting zones within the video frame.

#### ROI Types

1. **Horizontal Line**
   - Used for: Entrance/exit counting
   - Position: Y-coordinate (height position)
   - Direction: Top ↔ Bottom crossing

2. **Vertical Line**
   - Used for: Left/right movement
   - Position: X-coordinate (width position)
   - Direction: Left ↔ Right crossing

3. **Polygon Zone**
   - Used for: Complex area monitoring
   - Definition: Multiple (x, y) coordinate pairs
   - Flexible shape for irregular zones

#### ROI Configuration Options

**For Horizontal/Vertical Lines**:
```python
Position: 0.0 - 1.0 (normalized coordinates)
- 0.0 = top/left edge
- 0.5 = center
- 1.0 = bottom/right edge
```

**For Polygon Zones**:
```python
Example: [(0.2, 0.3), (0.8, 0.3), (0.7, 0.8), (0.3, 0.8)]
Defines a quadrilateral counting zone
```

## Live Streams Tab

### Video Display

**Layout**:
- Multiple video feeds displayed in grid
- Each stream shows:
  - Real-time video feed
  - Bounding boxes around detected persons
  - Unique tracking IDs
  - Optional tracking traces
  - FPS counter

**Annotations**:
- **Bounding Boxes**: Rectangle around each person
- **Tracking ID**: Unique number above each box
- **Confidence Score**: Detection confidence (if enabled)
- **Traces**: Historical trajectory paths

### Real-Time Metrics

Each stream displays:

1. **FPS (Frames Per Second)**
   - Processing speed indicator
   - Target: ≥15 FPS (real-time)
   - Displayed in top corner

2. **Latency**
   - Processing time per frame (milliseconds)
   - Lower is better
   - Target: <100ms

3. **Detection Count**
   - Current number of persons in frame
   - Updates every frame

4. **Tracking Statistics**
   - Currently visible: Active persons in frame
   - Total unique: Cumulative unique IDs seen
   - Top area count: Objects above ROI line
   - Bottom area count: Objects below ROI line

### Control Buttons

#### Start/Stop Processing
- **Start**: Begin video processing
- **Stop**: Pause processing (retains state)
- **Reset**: Clear all tracking state and restart

#### Visualization Options
- **Show Boxes**: Toggle bounding box display
- **Show IDs**: Toggle tracking ID labels
- **Show Traces**: Toggle trajectory visualization
- **Show ROI**: Toggle ROI line/zone display

#### Export Options
- **Save Frame**: Capture current frame as image
- **Export Metrics**: Download performance data (JSON)
- **Export Video**: Save processed video with annotations

## Metrics Dashboard Tab

### Current Session Metrics

Displays aggregated performance data for the current session:

```
┌─────────────────────────────────────────┐
│ Current Session Metrics                 │
├─────────────────────────────────────────┤
│ Average FPS: 49.2                       │
│ Average Latency: 11.5 ms                │
│ Total Persons Detected: 234             │
│ Total Unique IDs: 87                    │
│ Session Duration: 00:15:32              │
└─────────────────────────────────────────┘
```

### Validation Metrics

Shows model performance on validation dataset:

```
┌─────────────────────────────────────────┐
│ Validation Metrics                      │
├─────────────────────────────────────────┤
│ Precision: 0.927 ✅ (≥0.85)             │
│ Recall:    0.823 ✅ (≥0.80)             │
│ F1 Score:  0.872 ✅ (≥0.85)             │
│ Avg FPS:   49.2  ✅ (≥15)               │
└─────────────────────────────────────────┘
```

**Metric Definitions**:

- **Precision**: TP / (TP + FP)
  - Percentage of correct positive detections
  - High precision = Few false alarms

- **Recall**: TP / (TP + FN)
  - Percentage of actual persons detected
  - High recall = Few missed detections

- **F1 Score**: 2 × (Precision × Recall) / (Precision + Recall)
  - Harmonic mean of precision and recall
  - Balanced accuracy measure

- **FPS**: Frames processed per second
  - Real-time performance indicator

### Per-Stream Statistics

Detailed breakdown for each active stream:

```
Stream 1:
├── FPS: 52.3
├── Latency: 10.2 ms
├── Total Detections: 156
├── Unique Persons: 42
├── Top Area Count: 28
└── Bottom Area Count: 14

Stream 2:
├── FPS: 48.7
├── Latency: 12.8 ms
├── Total Detections: 203
├── Unique Persons: 61
├── Top Area Count: 35
└── Bottom Area Count: 26
```

### Visualization Charts

1. **FPS Over Time**
   - Line chart showing FPS trends
   - Helps identify performance degradation
   - Color-coded by stream

2. **Detection Heatmap**
   - Spatial distribution of detections
   - Shows high-traffic areas
   - Useful for traffic pattern analysis

3. **Tracking Statistics**
   - Bar chart of counts by stream
   - Comparison across streams
   - Total vs. visible persons

### Export Options

#### JSON Export
```json
{
  "session_metadata": {
    "start_time": "2024-01-15T14:30:00Z",
    "duration_seconds": 932,
    "model": "yolov8s.pt"
  },
  "performance": {
    "average_fps": 49.2,
    "average_latency_ms": 11.5,
    "frame_count": 45843
  },
  "validation_metrics": {
    "precision": 0.927,
    "recall": 0.823,
    "f1_score": 0.872
  },
  "per_stream": [
    {
      "stream_id": 1,
      "fps": 52.3,
      "total_detections": 156,
      "unique_persons": 42
    }
  ]
}
```

#### CSV Export
- Tabular format for analysis
- Includes frame-by-frame data
- Compatible with Excel, Pandas

## Information Tab

### Project Details

- **Version**: 1.0.0
- **Contributors**: Development team
- **License**: MIT
- **Repository**: GitHub link
- **Documentation**: Link to full docs

### Usage Instructions

Step-by-step guide for first-time users:

1. **Select Model**: Choose appropriate YOLO variant
2. **Configure Thresholds**: Adjust confidence/IOU
3. **Set Stream Count**: Define number of video streams
4. **Choose Sources**: Select webcam or upload videos
5. **Configure ROI**: Define counting zones (optional)
6. **Start Processing**: Click "Start" button
7. **Monitor Performance**: Check FPS and latency
8. **Export Results**: Download metrics when done

### Troubleshooting

Common issues and solutions:

**Low FPS (<15)**:
- Switch to lighter model (Nano/Small)
- Reduce number of streams
- Close other GPU-intensive applications
- Lower video resolution

**High False Positives**:
- Increase confidence threshold (0.30-0.40)
- Use higher-quality model (Medium/Large)
- Check lighting conditions

**Tracking ID Jumps**:
- Reduce confidence threshold (more stable detections)
- Increase IOU threshold (less aggressive NMS)
- Improve video quality

**Stream Not Opening**:
- Check video file format (MP4 recommended)
- Verify webcam permissions
- Ensure video file isn't corrupted

**GPU Not Detected**:
- Verify CUDA installation (NVIDIA)
- Check MPS availability (Apple Silicon)
- Reinstall PyTorch with GPU support

## Advanced Features

### Multi-Stream Tracking

**Independent Tracking**:
- Each stream has separate ByteTrack instance
- No ID conflicts between streams
- Per-stream counting statistics

**Synchronized Display**:
- All streams update simultaneously
- Shared configuration across streams
- Coordinated performance monitoring

### Tracking Persistence

**ID Persistence Logic**:
```
1. Person appears → Assign new ID
2. Person moves → Update position, keep ID
3. Person leaves frame → Mark as disappeared
4. If disappeared >30 frames → Remove from visible set
5. If person returns → May get new ID (no re-ID)
```

**Tracking Recovery**:
- Handles temporary occlusions
- Maintains IDs through brief disappearances
- Resets IDs after prolonged absence

### ROI Counting Logic

**Line Crossing Detection**:
```python
Previous frame: Person at y=0.4 (above line at y=0.5)
Current frame:  Person at y=0.6 (below line at y=0.5)
→ Crossing detected! Increment bottom count
```

**Zone Counting**:
```python
if point_in_polygon(person_center, roi_zone):
    zone_count += 1
```

### Performance Monitoring

**FPS Calculation**:
```python
FPS = Number of frames / Time elapsed
(using 30-frame moving average)
```

**Latency Measurement**:
```python
Latency = Frame processing time
= (Detection + Tracking + Annotation) time
```

## Best Practices

### Model Selection Strategy

1. **Webcam + Real-time**: YOLOv8n or YOLOv8s
2. **Recorded Video Analysis**: YOLOv8m or YOLOv8l
3. **Multiple Streams (2-4)**: YOLOv8n
4. **Single Stream + High Accuracy**: YOLOv8l

### Threshold Tuning

**Crowded Scenes**:
- Confidence: 0.30-0.40 (reduce false positives)
- IOU: 0.40-0.45 (aggressive NMS)

**Sparse Scenes**:
- Confidence: 0.20-0.30 (catch all persons)
- IOU: 0.45-0.50 (lenient NMS)

**Distant Objects**:
- Confidence: 0.15-0.25 (lower threshold)
- IOU: 0.50-0.55 (keep more boxes)

### ROI Placement

**Entrance/Exit Monitoring**:
```
Place horizontal line at doorway height:
- Position: 0.5 (center) for centered doors
- Position: 0.3/0.7 for offset doors
```

**Zone Counting**:
```
Define polygon around area of interest:
- Checkout area in retail
- Waiting area in hospital
- Restricted zone in security
```

### Performance Optimization

**Maximum Throughput**:
1. Use YOLOv8n
2. Reduce number of streams to 1-2
3. Lower confidence threshold (0.20)
4. Disable tracking traces

**Maximum Accuracy**:
1. Use YOLOv8l
2. Single stream only
3. Higher confidence threshold (0.35)
4. Enable all visualizations

**Balanced Configuration**:
1. Use YOLOv8s
2. 2-3 streams
3. Confidence: 0.25, IOU: 0.45
4. Enable boxes and IDs only

## Use Cases

### 1. Retail Analytics

**Objective**: Monitor store traffic and customer flow

**Configuration**:
- Model: YOLOv8s
- Streams: 2-3 (entrance, checkout, aisles)
- ROI: Horizontal lines at entry/exit
- Thresholds: Conf=0.30, IOU=0.45

**Metrics**:
- Total visitors per day
- Peak traffic hours
- Average dwell time
- Checkout line length

### 2. Security Monitoring

**Objective**: Detect and track persons in restricted areas

**Configuration**:
- Model: YOLOv8m (higher accuracy)
- Streams: 4 (multiple angles)
- ROI: Polygon zones for restricted areas
- Thresholds: Conf=0.35, IOU=0.40

**Metrics**:
- Unauthorized entry alerts
- Dwell time in restricted zones
- Unique person count
- Trajectory analysis

### 3. Event Management

**Objective**: Monitor crowd density and flow at events

**Configuration**:
- Model: YOLOv8n (speed priority)
- Streams: 3-4 (different sections)
- ROI: Multiple zones for sections
- Thresholds: Conf=0.25, IOU=0.45

**Metrics**:
- Real-time crowd count
- Section-wise distribution
- Flow rate through entrances
- Overcrowding alerts

### 4. Traffic Analysis

**Objective**: Study pedestrian movement patterns

**Configuration**:
- Model: YOLOv8s
- Streams: 2 (intersection views)
- ROI: Vertical/horizontal lines for crosswalks
- Thresholds: Conf=0.30, IOU=0.45

**Metrics**:
- Crossing frequency
- Wait time at signals
- Movement direction distribution
- Peak pedestrian hours

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Space` | Start/Stop processing |
| `R` | Reset tracking |
| `S` | Save current frame |
| `E` | Export metrics |
| `1-4` | Switch to stream view |
| `M` | Toggle metrics display |
| `B` | Toggle bounding boxes |
| `T` | Toggle tracking traces |

## API Integration (Advanced)

For programmatic access, the application can be extended with REST API:

```python
# Example: Get current metrics
GET /api/metrics → Returns JSON metrics

# Example: Start/stop stream
POST /api/stream/1/start → Start stream 1
POST /api/stream/1/stop → Stop stream 1

# Example: Update configuration
POST /api/config → Update model/thresholds
```

## Data Privacy

VisionTrack respects privacy:

- **No Data Storage**: Video frames not saved by default
- **Local Processing**: All computation on local device
- **No Cloud Uploads**: No external data transmission
- **Optional Export**: User controls metric export

**For Privacy-Sensitive Deployments**:
- Disable frame saving
- Use only local video sources
- Clear metrics after session
- Consider face blurring (future feature)

## System Requirements

### Minimum Requirements
- **CPU**: Intel i5 or equivalent
- **RAM**: 8 GB
- **GPU**: Optional (CPU mode supported)
- **Python**: 3.8+
- **OS**: Windows 10, macOS 10.15+, Ubuntu 20.04+

### Recommended Requirements
- **CPU**: Intel i7/AMD Ryzen 7 or better
- **RAM**: 16 GB
- **GPU**: NVIDIA GTX 1060+ or Apple M1+
- **Python**: 3.10+
- **Storage**: 5 GB available space

### Network Requirements
- **Local Use**: No network required
- **IP Cameras**: Stable LAN connection (10 Mbps+)
- **Cloud Deployment**: 50 Mbps upload (per stream)

## Support

For issues or questions:
- **Documentation**: See `docs/` folder
- **GitHub Issues**: File bug reports
- **Email**: support@visiontrack.example
- **Discord**: Join community server

## Changelog

### Version 1.0.0 (Current)
- Initial release
- Multi-stream support (1-4 streams)
- YOLOv8 integration (n/s/m/l variants)
- ByteTrack tracking
- ROI counting
- Streamlit interface
- Metrics export
- ONNX quantization

### Planned Features (v1.1.0)
- Face blurring for privacy
- Alert system for thresholds
- Historical data dashboard
- REST API interface
- Docker containerization
