"""
VisionTrack - Multi-Stream Person Detection and Tracking App
Real-time person detection, tracking, and counting with Streamlit interface.
"""

import streamlit as st
import cv2
import torch
import numpy as np
import time
import json
from pathlib import Path
import logging

from models.yolo_person_detection import YOLOPersonDetector
from utils.multi_stream_tracking_helpers import (
    MultiStreamTracker,
    FPSCounter,
    draw_fps_and_latency
)
from utils.counting_logic import (
    ROICounter,
    MultiStreamCounter,
    create_default_roi_line
)

# Configure logging
logging.basicConfig(
    filename="logs/app_errors.log",
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Page configuration
st.set_page_config(
    page_title="VisionTrack - Multi-Stream Tracking",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .status-success {
        color: #28a745;
    }
    .status-warning {
        color: #ffc107;
    }
    .status-error {
        color: #dc3545;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_detector(model_name="yolov8n.pt", conf_threshold=0.5, iou_threshold=0.7):
    """
    Load YOLO detector (cached).
    
    Args:
        model_name: YOLO model name or path
        conf_threshold: Confidence threshold
        iou_threshold: IOU threshold for NMS
        
    Returns:
        detector: YOLOPersonDetector instance
    """
    try:
        with st.spinner(f"Loading {model_name}..."):
            detector = YOLOPersonDetector(
                model_path=model_name,
                conf=conf_threshold,
                iou=iou_threshold
            )
        st.success(f"✅ Model {model_name} loaded successfully!")
        return detector
    except Exception as e:
        error_msg = str(e)
        logging.error(f"Failed to load detector: {e}")
        
        # Provide specific error messages
        if "PytorchStreamReader" in error_msg or "zip archive" in error_msg:
            st.error(f"❌ **Model Loading Error: Corrupted File**\n\n"
                    f"The model file `{model_name}` appears to be corrupted.\n\n"
                    f"**Solution:**\n"
                    f"1. The system will try to re-download automatically\n"
                    f"2. If that fails, manually delete the file: `~/.cache/ultralytics/{model_name}`\n"
                    f"3. Try selecting a different model (e.g., yolov8n.pt)\n"
                    f"4. Restart the app\n\n"
                    f"**Error details:** {error_msg}")
        else:
            st.error(f"❌ **Error loading detector:** {error_msg}\n\n"
                    f"**Troubleshooting:**\n"
                    f"- Check your internet connection (model may need to download)\n"
                    f"- Try selecting a different model\n"
                    f"- Ensure sufficient disk space")
        return None


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'stream_active' not in st.session_state:
        st.session_state.stream_active = {}
    if 'trackers' not in st.session_state:
        st.session_state.trackers = MultiStreamTracker()
    if 'counters' not in st.session_state:
        st.session_state.counters = MultiStreamCounter()
    if 'fps_counters' not in st.session_state:
        st.session_state.fps_counters = {}
    if 'video_stats' not in st.session_state:
        st.session_state.video_stats = {}  # Track video duration, fps, current frame
    if 'performance_metrics' not in st.session_state:
        st.session_state.performance_metrics = {
            'average_fps_per_stream': 0.0,
            'average_latency_ms': 0.0
        }


def process_frame(frame, detector, stream_id, enable_detection, enable_tracking, enable_counting, roi_position):
    """
    Process a single frame through the detection/tracking/counting pipeline.
    
    Args:
        frame: Input frame
        detector: YOLO detector
        stream_id: Stream identifier
        enable_detection: Whether to run detection
        enable_tracking: Whether to run tracking
        enable_counting: Whether to run counting
        roi_position: ROI line position (0.0 to 1.0)
        
    Returns:
        processed_frame: Annotated frame
        metrics: Processing metrics
    """
    start_time = time.time()
    
    processed_frame = frame.copy()
    detections = None
    tracked_detections = []
    counts = {'currently_in': 0, 'total_unique': 0, 'top_count': 0, 'bottom_count': 0}
    
    # Detection
    if enable_detection and detector:
        detections = detector.predict(frame)  # Returns supervision Detections
    
    # Tracking
    if enable_tracking and detections is not None and len(detections) > 0:
        tracked_detections = st.session_state.trackers.update_stream(stream_id, detections)
        processed_frame = st.session_state.trackers.annotate_frame(
            processed_frame,
            tracked_detections,
            stream_id
        )
    elif enable_detection and detections is not None and len(detections) > 0:
        # Only detection, no tracking - use supervision to annotate
        import supervision as sv
        box_annotator = sv.BoxAnnotator()
        processed_frame = box_annotator.annotate(scene=processed_frame, detections=detections)
    
    # Counting
    if enable_counting:
        # Initialize counter if not exists
        if stream_id not in st.session_state.counters.counters:
            h, w = frame.shape[:2]
            roi_line = create_default_roi_line((h, w), position=roi_position, direction="horizontal")
            st.session_state.counters.add_counter(stream_id, roi_line, direction="horizontal")
        
        # Update counts (even if no detections, to maintain state)
        counts_result = st.session_state.counters.update_stream(stream_id, tracked_detections)
        if counts_result:
            counts = counts_result
        
        # Draw ROI line only (no text on video)
        counter = st.session_state.counters.counters[stream_id]
        processed_frame = counter.draw_roi_line(processed_frame)
    
    # Calculate metrics
    processing_time = (time.time() - start_time) * 1000  # ms
    
    # Update FPS counter
    if stream_id not in st.session_state.fps_counters:
        st.session_state.fps_counters[stream_id] = FPSCounter()
    
    fps = st.session_state.fps_counters[stream_id].update()
    
    # Draw FPS and latency on frame
    processed_frame = draw_fps_and_latency(processed_frame, fps, processing_time)
    
    # Get detection count from supervision Detections object
    detection_count = len(detections) if detections is not None else 0
    
    metrics = {
        'detections': detection_count,
        'tracked_objects': len(tracked_detections),
        'fps': fps,
        'latency_ms': processing_time,
        'counts': {
            'currently_in': counts.get('currently_in', 0) if isinstance(counts, dict) else 0,
            'total_unique': counts.get('total_unique', 0) if isinstance(counts, dict) else 0,
            'top_count': counts.get('top_count', 0) if isinstance(counts, dict) else 0,
            'bottom_count': counts.get('bottom_count', 0) if isinstance(counts, dict) else 0
        }
    }
    
    return processed_frame, metrics


def save_performance_metrics():
    """Save performance metrics to JSON file."""
    try:
        from datetime import datetime
        
        metrics_path = Path("reports/performance_metrics.json")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load existing metrics if available
        existing_metrics = {}
        if metrics_path.exists():
            try:
                with open(metrics_path, 'r') as f:
                    existing_metrics = json.load(f)
            except:
                pass
        
        # Update with current session metrics
        existing_metrics.update(st.session_state.performance_metrics)
        existing_metrics['last_updated'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        with open(metrics_path, 'w') as f:
            json.dump(existing_metrics, f, indent=2)
        
        return True
    except Exception as e:
        logging.error(f"Failed to save metrics: {e}")
        return False


def main():
    """Main Streamlit app."""
    
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🎥 VisionTrack - Multi-Stream Person Tracking</h1>', unsafe_allow_html=True)
    
    # Sidebar controls
    st.sidebar.title("⚙️ Configuration")
    
    # Model settings
    st.sidebar.subheader("Model Settings")
    model_options = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"]
    selected_model = st.sidebar.selectbox("YOLO Model", model_options, index=0)
    conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
    iou_threshold = st.sidebar.slider("IOU Threshold", 0.0, 1.0, 0.7, 0.05)
    
    # Add a button to clear model cache
    if st.sidebar.button("🔄 Reload Model", help="Clear cache and reload the model. Use if model fails to load."):
        st.cache_resource.clear()
        st.rerun()
    
    # Load detector
    detector = load_detector(selected_model, conf_threshold, iou_threshold)
    
    # Device info
    if torch.backends.mps.is_available():
        device_status = "✅ MPS (Apple Silicon)"
        st.sidebar.success(f"**Device:** {device_status}")
    elif torch.cuda.is_available():
        device_status = "✅ CUDA"
        st.sidebar.success(f"**Device:** {device_status}")
        st.sidebar.info(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        device_status = "⚠️ CPU"
        st.sidebar.warning(f"**Device:** {device_status}")
    
    # Stream configuration
    st.sidebar.subheader("Stream Configuration")
    
    num_streams = st.sidebar.number_input("Number of Streams", min_value=1, max_value=4, value=1)
    
    # ROI settings (per-stream)
    st.sidebar.subheader("ROI Configuration")
    roi_positions = {}
    for i in range(num_streams):
        roi_positions[i] = st.sidebar.slider(
            f"Stream {i+1} ROI Line Position",
            0.0, 1.0, 0.5, 0.05,
            key=f"roi_position_{i}",
            help=f"Vertical position of counting line for Stream {i+1} (0.0=top, 1.0=bottom)"
        )
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["📹 Live Streams", "📊 Metrics", "ℹ️ Info"])
    
    with tab1:
        st.subheader("Live Video Streams")
        
        # Get available video files
        video_dir = Path("data/raw_videos")
        video_dir.mkdir(parents=True, exist_ok=True)
        video_files = []
        for ext in ['.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV']:
            video_files.extend([f.name for f in video_dir.glob(f'*{ext}')])
        
        if not video_files:
            video_files = ["No videos found - add to data/raw_videos/"]
        
        # Create stream sources
        stream_sources = []
        cols = st.columns(num_streams)
        
        for i in range(num_streams):
            with cols[i]:
                st.markdown(f"**Stream {i+1}**")
                source_type = st.selectbox(
                    f"Source Type",
                    ["Webcam", "Video File"],
                    index=1,
                    key=f"source_type_{i}"
                )
                
                if source_type == "Webcam":
                    source = st.number_input(
                        f"Webcam Index",
                        min_value=0,
                        max_value=10,
                        value=i,
                        key=f"webcam_{i}"
                    )
                else:
                    # Dropdown for video files
                    default_idx = 0
                    if i == 0 and "sample.mp4" in video_files:
                        default_idx = video_files.index("sample.mp4")
                    elif i == 0 and "sample1.mp4" in video_files:
                        default_idx = video_files.index("sample1.mp4")
                    
                    selected_video = st.selectbox(
                        f"Video File",
                        video_files,
                        index=default_idx,
                        key=f"video_path_{i}"
                    )
                    source = str(video_dir / selected_video)
                
                stream_sources.append(source)
        
        # Start/Stop button
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            start_button = st.button("▶️ Start Streams", type="primary")
        with col2:
            stop_button = st.button("⏸️ Stop Streams")
        with col3:
            reset_button = st.button("🔄 Reset Counters")
        
        if reset_button:
            st.session_state.counters.reset_all()
            for fps_counter in st.session_state.fps_counters.values():
                fps_counter.reset()
            st.success("Counters reset!")
        
        # Video placeholders
        video_placeholders = []
        metric_placeholders = []
        
        stream_cols = st.columns(num_streams)
        for i in range(num_streams):
            with stream_cols[i]:
                st.markdown(f"### Stream {i+1}")
                video_placeholders.append(st.empty())
                metric_placeholders.append(st.empty())
        
        # Stream processing
        if start_button:
            if not detector:
                st.error("Detector not loaded. Please check model configuration.")
            else:
                # Open video captures
                caps = []
                for idx, source in enumerate(stream_sources):
                    try:
                        cap = cv2.VideoCapture(source)
                        if not cap.isOpened():
                            st.error(f"Failed to open stream {idx+1}: {source}")
                            cap = None
                        else:
                            # Get video properties for timeline tracking
                            stream_id = f"stream_{idx}"
                            st.session_state.video_stats[stream_id] = {
                                'fps': cap.get(cv2.CAP_PROP_FPS),
                                'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                                'current_frame': 0,
                                'duration_sec': 0.0
                            }
                            # Calculate duration
                            if st.session_state.video_stats[stream_id]['fps'] > 0:
                                st.session_state.video_stats[stream_id]['duration_sec'] = (
                                    st.session_state.video_stats[stream_id]['total_frames'] / 
                                    st.session_state.video_stats[stream_id]['fps']
                                )
                        caps.append(cap)
                    except Exception as e:
                        logging.error(f"Error opening stream {idx+1}: {e}")
                        st.error(f"Error opening stream {idx+1}: {e}")
                        caps.append(None)
                
                # Process streams
                try:
                    frame_count = 0  # Track frames for periodic saving
                    while True:
                        all_metrics = []
                        
                        for idx, cap in enumerate(caps):
                            if cap is None or not cap.isOpened():
                                continue
                            
                            stream_id = f"stream_{idx}"
                            
                            # Update current frame position
                            if stream_id in st.session_state.video_stats:
                                st.session_state.video_stats[stream_id]['current_frame'] = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                            
                            ret, frame = cap.read()
                            if not ret:
                                # Try to restart from beginning for video files
                                if isinstance(stream_sources[idx], str):
                                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                    if stream_id in st.session_state.video_stats:
                                        st.session_state.video_stats[stream_id]['current_frame'] = 0
                                    ret, frame = cap.read()
                                    if not ret:
                                        continue
                                else:
                                    continue
                            
                            # Process frame
                            processed_frame, metrics = process_frame(
                                frame,
                                detector,
                                stream_id,
                                True,
                                True,
                                True,
                                roi_positions.get(stream_id, 0.5)
                            )
                            
                            # Convert BGR to RGB for Streamlit
                            processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                            
                            # Display frame
                            video_placeholders[idx].image(processed_frame_rgb, use_container_width=True)
                            
                            # Display metrics with timeline
                            with metric_placeholders[idx]:
                                st.markdown("---")
                                
                                # Timeline progress bar (for video files)
                                if stream_id in st.session_state.video_stats:
                                    stats = st.session_state.video_stats[stream_id]
                                    if stats['total_frames'] > 0:
                                        progress = stats['current_frame'] / stats['total_frames']
                                        st.progress(progress, text="")
                                        
                                        # Time display
                                        elapsed = stats['current_frame'] / stats['fps'] if stats['fps'] > 0 else 0
                                        remaining = stats['duration_sec'] - elapsed
                                        
                                        time_col1, time_col2, time_col3 = st.columns(3)
                                        with time_col1:
                                            st.markdown(f"<div style='text-align: center;'>⏱️ {int(elapsed//60):02d}:{int(elapsed%60):02d}</div>", unsafe_allow_html=True)
                                        with time_col2:
                                            st.markdown(f"<div style='text-align: center;'>⏳ {int(remaining//60):02d}:{int(remaining%60):02d}</div>", unsafe_allow_html=True)
                                        with time_col3:
                                            st.markdown(f"<div style='text-align: center;'>📊 {int(stats['duration_sec']//60):02d}:{int(stats['duration_sec']%60):02d}</div>", unsafe_allow_html=True)
                                
                                st.markdown("---")
                                
                                # Metrics in a more stable layout
                                metrics_html = f"""
                                <div style='display: flex; justify-content: space-around; padding: 10px; background-color: #f0f2f6; border-radius: 5px; margin-bottom: 10px;'>
                                    <div style='text-align: center;'>
                                        <div style='font-size: 12px; color: #666;'>Detections</div>
                                        <div style='font-size: 24px; font-weight: bold;'>{metrics['detections']}</div>
                                    </div>
                                    <div style='text-align: center;'>
                                        <div style='font-size: 12px; color: #666;'>Tracked</div>
                                        <div style='font-size: 24px; font-weight: bold;'>{metrics['tracked_objects']}</div>
                                    </div>
                                    <div style='text-align: center;'>
                                        <div style='font-size: 12px; color: #666;'>FPS</div>
                                        <div style='font-size: 24px; font-weight: bold;'>{metrics['fps']:.1f}</div>
                                    </div>
                                </div>
                                """
                                st.markdown(metrics_html, unsafe_allow_html=True)
                                
                                
                                counting_html = f"""
                                    <div style='display: flex; justify-content: space-around; padding: 10px; background-color: #e8f4f8; border-radius: 5px; margin-bottom: 10px;'>
                                        <div style='text-align: center;'>
                                            <div style='font-size: 12px; color: #666;'>Currently In</div>
                                            <div style='font-size: 24px; font-weight: bold; color: #1f77b4;'>{metrics['counts']['currently_in']}</div>
                                        </div>
                                        <div style='text-align: center;'>
                                            <div style='font-size: 12px; color: #666;'>Total</div>
                                            <div style='font-size: 24px; font-weight: bold; color: #2ca02c;'>{metrics['counts']['total_unique']}</div>
                                        </div>
                                    </div>
                                    """
                                st.markdown(counting_html, unsafe_allow_html=True)
                            
                            all_metrics.append(metrics)
                        
                        # Update global metrics
                        if all_metrics:
                            avg_fps = np.mean([m['fps'] for m in all_metrics])
                            avg_latency = np.mean([m['latency_ms'] for m in all_metrics])
                            st.session_state.performance_metrics['average_fps_per_stream'] = avg_fps
                            st.session_state.performance_metrics['average_latency_ms'] = avg_latency
                            
                            # Save metrics periodically (every 100 frames)
                            frame_count += 1
                            if frame_count % 100 == 0:
                                save_performance_metrics()
                        
                        # Check for stop
                        if stop_button:
                            break
                        
                        # Small delay to prevent blocking
                        time.sleep(0.001)
                        
                except KeyboardInterrupt:
                    pass
                except Exception as e:
                    logging.error(f"Stream processing error: {e}")
                    st.error(f"Error during stream processing: {e}")
                finally:
                    # Save performance metrics before cleanup
                    save_performance_metrics()
                    
                    # Release resources
                    for cap in caps:
                        if cap is not None:
                            cap.release()
    
    with tab2:
        st.subheader("Performance Metrics")
        
        # Live streaming metrics (always show current session)
        st.markdown("### 🎥 Current Session Performance")
        col1, col2, col3 = st.columns(3)
        
        current_fps = st.session_state.performance_metrics['average_fps_per_stream']
        current_latency = st.session_state.performance_metrics['average_latency_ms']
        
        with col1:
            st.metric(
                "Current FPS",
                f"{current_fps:.1f}",
                delta="✅ Target: ≥15" if current_fps >= 15 else "⚠️ Below target" if current_fps > 0 else "Not streaming"
            )
        
        with col2:
            st.metric(
                "Current Latency",
                f"{current_latency:.1f} ms" if current_latency > 0 else "Not measured",
                delta=None
            )
        
        with col3:
            device_name = "MPS" if torch.backends.mps.is_available() else ("CUDA" if torch.cuda.is_available() else "CPU")
            st.metric(
                "Device",
                device_name,
                delta=None
            )
        
        # Check if validation metrics exist (from test_system.py or training)
        st.markdown("---")
        st.markdown("### 📊 Model Validation Metrics")
        
        st.info("💡 **Note:** Model validation metrics (Precision, Recall, F1-Score) are calculated during training or offline validation. Run model training or `python test_system.py` to generate these metrics.")
        
        metrics_file = Path("reports/performance_metrics.json")
        if metrics_file.exists():
            try:
                with open(metrics_file, 'r') as f:
                    saved_metrics = json.load(f)
                
                # Check if we have MEANINGFUL validation metrics (non-zero values from training)
                has_validation = (
                    saved_metrics.get('detection_precision', 0) > 0 or
                    saved_metrics.get('detection_recall', 0) > 0 or
                    saved_metrics.get('f1_score', 0) > 0
                )
                
                if has_validation:
                    val_col1, val_col2, val_col3, val_col4 = st.columns(4)
                    
                    with val_col1:
                        precision = saved_metrics.get('detection_precision', 0)
                        precision_passed = precision >= 0.85
                        st.metric(
                            "Precision",
                            f"{precision:.3f}",
                            delta="✅ Passed" if precision_passed else "❌ Failed"
                        )
                    
                    with val_col2:
                        recall = saved_metrics.get('detection_recall', 0)
                        recall_passed = recall >= 0.80
                        st.metric(
                            "Recall",
                            f"{recall:.3f}",
                            delta="✅ Passed" if recall_passed else "❌ Failed"
                        )
                    
                    with val_col3:
                        f1 = saved_metrics.get('f1_score', 0)
                        f1_passed = f1 >= 0.85
                        st.metric(
                            "F1-Score",
                            f"{f1:.3f}",
                            delta="✅ Passed" if f1_passed else "❌ Failed"
                        )
                    
                    with val_col4:
                        val_fps = saved_metrics.get('average_fps_per_stream', 0)
                        # Only show FPS validation if it's been set (non-zero)
                        if val_fps > 0:
                            fps_passed = val_fps >= 15
                            st.metric(
                                "Last Recorded FPS",
                                f"{val_fps:.1f}",
                                delta="✅ Passed" if fps_passed else "❌ Below target"
                            )
                        else:
                            st.metric(
                                "Last Recorded FPS",
                                "Not measured",
                                delta="Start streaming to measure",
                                help="This shows the FPS from your last streaming session"
                            )
                    
                    # Overall status
                    all_passed = precision_passed and recall_passed and f1_passed and fps_passed
                    if all_passed:
                        st.success("🎉 All validation thresholds passed!")
                    else:
                        st.warning("⚠️ Some validation thresholds not met. Consider model fine-tuning or parameter adjustment.")
                    
                    # Thresholds reference
                    with st.expander("📋 View Validation Thresholds"):
                        thresholds = saved_metrics.get('thresholds', {
                            'min_precision': 0.85,
                            'min_recall': 0.80,
                            'min_f1_score': 0.85,
                            'min_fps': 15
                        })
                        st.json(thresholds)
                    
                    # Training/validation details
                    if 'training_details' in saved_metrics:
                        with st.expander("🔧 Training Details"):
                            st.json(saved_metrics['training_details'])
                    
                    if 'test_details' in saved_metrics:
                        with st.expander("🧪 Test Details"):
                            st.json(saved_metrics['test_details'])
                    
                    # Timestamp
                    if saved_metrics.get('last_updated'):
                        st.caption(f"Last updated: {saved_metrics.get('last_updated', 'Unknown')}")
                else:
                    st.info("ℹ️ **No training metrics available yet.**\n\n"
                           "These metrics (Precision, Recall, F1-Score) are generated during model training or validation.\n\n"
                           "**To generate these metrics:**\n"
                           "- Run `python models/yolo_person_detection.py` to train the model\n"
                           "- Or create a test/validation script to evaluate the model\n\n"
                           "**Current Status:**\n"
                           f"- Streaming FPS: {saved_metrics.get('average_fps_per_stream', 0):.1f} ✅\n"
                           "- Model validation: Pending ⏳")
                    
            except Exception as e:
                st.warning(f"Could not load validation metrics: {e}")
        else:
            st.info("ℹ️ **No metrics file found.**\n\n"
                   "**To generate validation metrics:**\n"
                   "- Run `python models/yolo_person_detection.py` to train/validate the model\n"
                   "- Or start streaming to generate FPS metrics\n\n"
                   "Metrics will be saved to `reports/performance_metrics.json`")
        
        # Display full metrics JSON
        st.markdown("---")
        st.markdown("### 📄 Complete Metrics Data")
        
        if metrics_file.exists():
            try:
                with open(metrics_file, 'r') as f:
                    all_metrics = json.load(f)
                st.json(all_metrics)
            except:
                st.error("Failed to load metrics file")
        else:
            st.info("No metrics file available yet.")
    
    with tab3:
        st.subheader("About VisionTrack")
        
        st.markdown("""
        **VisionTrack** is an advanced computer vision system for real-time person detection, 
        tracking, and counting across multiple video streams.
        
        ### Features
        - 🎯 **Person Detection**: YOLOv8-based detection with GPU acceleration
        - 🔍 **Multi-Stream Tracking**: Track individuals across multiple video feeds
        - 📊 **ROI Counting**: Count people entering/exiting regions of interest
        - ⚡ **Real-Time Performance**: Optimized for smooth, real-time processing
        - 🎛️ **Interactive Controls**: Toggle features and adjust settings on the fly
        
        ### System Requirements
        - Python 3.8+
        - CUDA-capable GPU (recommended)
        - 8GB+ RAM
        
        ### Model Information
        """)
        
        if detector:
            model_info = detector.get_model_info()
            st.json(model_info)
        
        st.markdown("""
        ### Usage Instructions
        1. **Configure** model settings and features in the sidebar
        2. **Select** video sources for each stream
        3. **Start** streaming to begin detection and tracking
        4. **Monitor** performance metrics in real-time
        5. **Save** results and metrics for analysis
        
        ### Validation Criteria
        The system meets project requirements when:
        - Precision ≥ 0.85
        - Recall ≥ 0.80
        - F1-score ≥ 0.85
        - Average FPS ≥ 15 (for 720p video)
        """)


if __name__ == "__main__":
    main()
