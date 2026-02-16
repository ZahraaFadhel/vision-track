import supervision as sv
import numpy as np

class ROICounter:
    def __init__(self, polygon, resolution_wh):
        """
        Initializes the ROI counter.
        polygon: List of (x, y) points defining the ROI polygon.
        resolution_wh: Tuple (width, height) of the video frame.
        """
        self.polygon = np.array(polygon)
        self.resolution_wh = resolution_wh
        self.zone = sv.PolygonZone(polygon=self.polygon, frame_resolution_wh=resolution_wh)
        # supervision < 0.15 uses PolygonZoneAnnotator differently, but recent versions are robust.
        # We will assume supervision >= 0.12
        self.zone_annotator = sv.PolygonZoneAnnotator(
            zone=self.zone,
            color=sv.Color.WHITE,
            thickness=2,
            text_thickness=1,
            text_scale=0.5
        )

    def update(self, detections):
        """
        Updates the zone with new detections.
        detections: supervision.Detections object
        Returns: current count in zone
        """
        self.zone.trigger(detections=detections)
        return self.zone.current_count

    def annotate(self, frame):
        """Draws the ROI and count on the frame."""
        return self.zone_annotator.annotate(scene=frame)

class LineCounter:
    def __init__(self, start_point, end_point):
        self.start_point = start_point
        self.end_point = end_point
        self.is_horizontal = abs(start_point[1] - end_point[1]) < abs(start_point[0] - end_point[0])
        self.line_coord = start_point[1] if self.is_horizontal else start_point[0]
        
        # Track people in top and bottom areas
        self.top_count = 0
        self.bottom_count = 0
        
        # Frame-based counting (currently visible people)
        self.currently_visible_ids = set()  # IDs currently in frame
        self.all_seen_ids = set()  # All unique IDs ever seen
        self.last_seen_frame = {}  # tracker_id -> frame counter (for timeout)
        self.frame_counter = 0
        self.disappear_threshold = 30  # Frames before considering someone has left
        
        # For supervision compatibility
        self.in_count = 0
        self.out_count = 0

    def update(self, detections):
        """
        Update counting logic based on detections.
        Counts people currently visible in frame AND in top/bottom areas.
        
        Returns: (currently_in, total_unique, top_count, bottom_count)
        """
        self.frame_counter += 1
        self.top_count = 0
        self.bottom_count = 0
        
        # Get current frame's tracked IDs
        current_frame_ids = set()
        if detections is not None and hasattr(detections, 'tracker_id') and detections.tracker_id is not None and len(detections.tracker_id) > 0:
            current_frame_ids = set(int(tid) for tid in detections.tracker_id)
        
        # Update last seen frame for visible IDs
        for tid in current_frame_ids:
            self.last_seen_frame[tid] = self.frame_counter
            self.all_seen_ids.add(tid)
        
        # Clean up IDs that haven't been seen for a while (left the frame)
        ids_to_remove = []
        for tid, last_frame in self.last_seen_frame.items():
            if self.frame_counter - last_frame > self.disappear_threshold:
                ids_to_remove.append(tid)
        
        for tid in ids_to_remove:
            self.last_seen_frame.pop(tid, None)
        
        # Currently visible = IDs seen recently
        self.currently_visible_ids = set(
            tid for tid, last_frame in self.last_seen_frame.items()
            if self.frame_counter - last_frame <= 5  # Within last 5 frames = still visible
        )
        
        # Count top and bottom areas
        if detections is not None and len(detections) > 0:
            # Get bounding boxes
            if hasattr(detections, 'xyxy') and detections.xyxy is not None:
                boxes = detections.xyxy
                
                for box in boxes:
                    # Calculate centroid y-coordinate (vertical center of bounding box)
                    centroid_y = (box[1] + box[3]) / 2
                    
                    # Determine if person is above or below the line
                    if self.is_horizontal:
                        if centroid_y < self.line_coord:
                            self.top_count += 1
                        else:
                            self.bottom_count += 1
        
        # Calculate currently in and total unique
        currently_in = len(self.currently_visible_ids)
        total_unique = len(self.all_seen_ids)
        
        # Update for supervision compatibility
        self.in_count = currently_in
        self.out_count = total_unique - currently_in
        
        return currently_in, total_unique, self.top_count, self.bottom_count

    def draw_roi_line(self, frame):
        """Draw the ROI line with text annotations showing top and bottom counts."""
        import cv2
        
        # Draw a yellow horizontal line
        color = (0, 255, 255)  # Yellow in BGR
        thickness = 3
        cv2.line(frame, self.start_point, self.end_point, color, thickness)
        
        # Get frame dimensions
        h, w = frame.shape[:2]
        
        # Text properties
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        font_thickness = 2
        text_color = (0, 255, 255)  # Yellow
        bg_color = (0, 0, 0)  # Black background for text
        
        # Draw "TOP" text above the line
        top_text = f"TOP: {self.top_count}"
        (text_width, text_height), baseline = cv2.getTextSize(top_text, font, font_scale, font_thickness)
        
        # Position for top text (center horizontally, above the line)
        top_x = (w - text_width) // 2
        top_y = max(self.line_coord - 20, text_height + 10)  # 20px above line, or at top if near edge
        
        # Draw background rectangle for top text
        cv2.rectangle(frame, 
                     (top_x - 5, top_y - text_height - 5), 
                     (top_x + text_width + 5, top_y + baseline + 5),
                     bg_color, -1)
        
        # Draw top text
        cv2.putText(frame, top_text, (top_x, top_y), font, font_scale, text_color, font_thickness)
        
        # Draw "BOTTOM" text below the line
        bottom_text = f"BOTTOM: {self.bottom_count}"
        (text_width, text_height), baseline = cv2.getTextSize(bottom_text, font, font_scale, font_thickness)
        
        # Position for bottom text (center horizontally, below the line)
        bottom_x = (w - text_width) // 2
        bottom_y = min(self.line_coord + text_height + 20, h - 10)  # 20px below line, or at bottom if near edge
        
        # Draw background rectangle for bottom text
        cv2.rectangle(frame, 
                     (bottom_x - 5, bottom_y - text_height - 5), 
                     (bottom_x + text_width + 5, bottom_y + baseline + 5),
                     bg_color, -1)
        
        # Draw bottom text
        cv2.putText(frame, bottom_text, (bottom_x, bottom_y), font, font_scale, text_color, font_thickness)
        
        return frame

    def annotate(self, frame):
        # We pass 'self' as the line_counter because the annotator just needs 
        # an object with 'in_count' and 'out_count' attributes.
        return self.line_zone_annotator.annotate(frame, line_counter=self)


class MultiStreamCounter:
    """Manages counting logic across multiple streams."""
    
    def __init__(self):
        self.counters = {}  # stream_id -> ROICounter or LineCounter
        
    def add_counter(self, stream_id, roi_line, direction="horizontal", counter_type="line"):
        """
        Add a counter for a specific stream.
        
        Args:
            stream_id: Stream identifier
            roi_line: Either a polygon (list of points) or tuple (start_point, end_point) for line
            direction: "horizontal" or "vertical" (for line counters)
            counter_type: "line" or "roi"
        """
        if counter_type == "roi":
            # Assume roi_line is a polygon and we need resolution
            # For now, use a default resolution - this should be passed properly
            self.counters[stream_id] = ROICounter(roi_line, resolution_wh=(1920, 1080))
        else:
            # Line counter
            if isinstance(roi_line, tuple) and len(roi_line) == 2:
                start_point, end_point = roi_line
                self.counters[stream_id] = LineCounter(start_point, end_point)
            else:
                raise ValueError("For line counter, roi_line must be a tuple of (start_point, end_point)")
    
    def update_stream(self, stream_id, detections):
        """
        Update counts for a specific stream.
        
        Args:
            stream_id: Stream identifier
            detections: supervision Detections object or list of detections
            
        Returns:
            Dictionary with count information
        """
        if stream_id not in self.counters:
            return {'currently_in': 0, 'total_unique': 0, 'top_count': 0, 'bottom_count': 0}
        
        counter = self.counters[stream_id]
        
        # Convert list of detections to supervision Detections if needed
        if isinstance(detections, list):
            # Create a mock Detections object
            import supervision as sv
            if len(detections) == 0:
                detections = sv.Detections.empty()
        
        if isinstance(counter, ROICounter):
            current_count = counter.update(detections)
            return {
                'currently_in': current_count,
                'total_unique': current_count,
                'top_count': current_count,
                'bottom_count': 0  # ROI doesn't have top/bottom
            }
        elif isinstance(counter, LineCounter):
            currently_in, total_unique, top_count, bottom_count = counter.update(detections)
            return {
                'currently_in': currently_in,
                'total_unique': total_unique,
                'top_count': top_count,
                'bottom_count': bottom_count
            }
        
        return {'currently_in': 0, 'total_unique': 0, 'top_count': 0, 'bottom_count': 0}
    
    def reset_stream(self, stream_id):
        """Reset counter for a specific stream."""
        if stream_id in self.counters:
            counter = self.counters[stream_id]
            if isinstance(counter, LineCounter):
                counter.in_count = 0
                counter.out_count = 0
                counter.top_count = 0
                counter.bottom_count = 0
                counter.currently_visible_ids = set()
                counter.all_seen_ids = set()
                counter.last_seen_frame = {}
                counter.frame_counter = 0
    
    def reset_all(self):
        """Reset all stream counters."""
        for stream_id in self.counters:
            self.reset_stream(stream_id)


def create_default_roi_line(frame_shape, position=0.5, direction="horizontal"):
    """
    Create a default ROI line based on frame dimensions.
    
    Args:
        frame_shape: Tuple of (height, width)
        position: Position of line (0.0 to 1.0)
        direction: "horizontal" or "vertical"
        
    Returns:
        Tuple of (start_point, end_point) for the line
    """
    h, w = frame_shape
    
    if direction == "horizontal":
        y = int(h * position)
        return ((0, y), (w, y))
    else:  # vertical
        x = int(w * position)
        return ((x, 0), (x, h))
