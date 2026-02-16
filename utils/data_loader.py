import cv2
import os

class VideoLoader:
    def __init__(self, source):
        """
        Initializes the VideoLoader.
        source: Path to video file or camera index (int).
        """
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video source: {source}")

    def get_frame(self):
        """Yields frames from the video source."""
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame

    def get_video_info(self):
        """Returns width, height, fps."""
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return width, height, fps

    def release(self):
        self.cap.release()

def list_videos(directory):
    """Lists all video files in a directory."""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    return [os.path.join(directory, f) for f in os.listdir(directory)
            if os.path.splitext(f)[1].lower() in video_extensions]
