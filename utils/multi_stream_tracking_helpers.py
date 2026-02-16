import cv2
import threading
import queue
import time
import supervision as sv
import numpy as np
from collections import deque


class MultiStreamTracker:
    """Manages tracking across multiple video streams."""
    
    def __init__(self):
        self.trackers = {}  # stream_id -> ByteTrack tracker
        
    def update_stream(self, stream_id, detections):
        """
        Update tracking for a specific stream.
        
        Args:
            stream_id: Stream identifier
            detections: supervision Detections object
            
        Returns:
            List of tracked detections with tracker_id
        """
        if stream_id not in self.trackers:
            self.trackers[stream_id] = sv.ByteTrack()
        
        # Update tracker with detections
        tracked = self.trackers[stream_id].update_with_detections(detections)
        return tracked
    
    def annotate_frame(self, frame, detections, stream_id):
        """
        Annotate frame with bounding boxes and tracking IDs.
        
        Args:
            frame: Input frame
            detections: Tracked detections
            stream_id: Stream identifier
            
        Returns:
            Annotated frame
        """
        # Use supervision annotators
        box_annotator = sv.BoxAnnotator()
        label_annotator = sv.LabelAnnotator()
        trace_annotator = sv.TraceAnnotator()
        
        # Annotate
        annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
        
        # Add labels with tracker IDs
        if detections.tracker_id is not None:
            labels = [f"#{int(tid)}" for tid in detections.tracker_id]
            annotated_frame = label_annotator.annotate(
                scene=annotated_frame, 
                detections=detections, 
                labels=labels
            )
        
        # Add traces
        annotated_frame = trace_annotator.annotate(scene=annotated_frame, detections=detections)
        
        return annotated_frame
    
    def reset_stream(self, stream_id):
        """Reset tracker for a specific stream."""
        if stream_id in self.trackers:
            self.trackers[stream_id] = sv.ByteTrack()
    
    def reset_all(self):
        """Reset all stream trackers."""
        self.trackers = {}


class FPSCounter:
    """Calculate FPS using a moving average."""
    
    def __init__(self, window_size=30):
        self.timestamps = deque(maxlen=window_size)
        
    def update(self):
        """Update with current timestamp and return FPS."""
        self.timestamps.append(time.time())
        
        if len(self.timestamps) < 2:
            return 0.0
        
        # Calculate FPS from time difference
        time_diff = self.timestamps[-1] - self.timestamps[0]
        if time_diff > 0:
            fps = (len(self.timestamps) - 1) / time_diff
        else:
            fps = 0.0
        
        return fps
    
    def reset(self):
        """Reset the counter."""
        self.timestamps.clear()


def draw_fps_and_latency(frame, fps, latency_ms):
    """
    Draw FPS and latency information on frame.
    
    Args:
        frame: Input frame
        fps: Frames per second
        latency_ms: Processing latency in milliseconds
        
    Returns:
        Frame with FPS and latency overlay
    """
    # Draw semi-transparent background
    overlay = frame.copy()
    h, w = frame.shape[:2]
    
    # Top-left info box
    cv2.rectangle(overlay, (5, 5), (200, 60), (0, 0, 0), -1)
    frame_with_overlay = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    
    # Text
    fps_text = f"FPS: {fps:.1f}"
    latency_text = f"Latency: {latency_ms:.1f}ms"
    
    cv2.putText(
        frame_with_overlay, 
        fps_text, 
        (10, 25), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.6, 
        (0, 255, 0), 
        2
    )
    cv2.putText(
        frame_with_overlay, 
        latency_text, 
        (10, 50), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.6, 
        (0, 255, 255), 
        2
    )
    
    return frame_with_overlay


class StreamHandler:
    def __init__(self, source, stream_id):
        self.source = source
        self.stream_id = stream_id
        self.cap = cv2.VideoCapture(source)
        self.q = queue.Queue(maxsize=10) # buffer
        self.running = False
        self.thread = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            if not self.cap.isOpened():
                break
            ret, frame = self.cap.read()
            if not ret:
                # Loop video if it's a file path (string)
                if isinstance(self.source, str):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            # Keep queue size small to ensure real-time
            if not self.q.full():
                self.q.put(frame)
            else:
                try:
                    self.q.get_nowait()
                    self.q.put(frame)
                except queue.Empty:
                    pass

            # Respect video FPS for files to avoid 'fast-forward' effect and maintain tracking continuity
            if isinstance(self.source, str) and not str(self.source).isdigit():
                fps = self.cap.get(cv2.CAP_PROP_FPS)
                if fps > 0:
                    time.sleep(1.0 / fps)
                else:
                    time.sleep(0.01)
            else:
                time.sleep(0.001)

    def read(self):
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()
        self.cap.release()
