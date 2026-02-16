import cv2
import numpy as np
import os

def resize_frame(frame, width=640, height=640):
    """Resizes a frame to the specified dimensions."""
    return cv2.resize(frame, (width, height))

def normalize_frame(frame):
    """Normalizes pixel values to [0, 1]."""
    return frame.astype(np.float32) / 255.0

def validate_yolo_annotation(filepath):
    """
    Validates a YOLO annotation file.
    Expected format: class_id x_center y_center width height
    Values should be normalized between 0 and 1.
    """
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                return False, "Invalid number of columns"

            class_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]

            if not all(0 <= x <= 1 for x in coords):
                return False, "Coordinates out of bounds [0, 1]"

        return True, "Valid"
    except Exception as e:
        return False, str(e)
