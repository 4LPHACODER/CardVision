import threading
import time
from typing import Optional
from .model_config import MODEL_CONFIG

try:
    import cv2
except Exception:
    cv2 = None

class CameraStream:
    def __init__(self, camera_index: int = None, width: int = None, height: int = None):
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required.")
        self.camera_index = camera_index if camera_index is not None else MODEL_CONFIG["CAMERA_INDEX"]
        self.width = width if width is not None else MODEL_CONFIG["FRAME_WIDTH"]
        self.height = height if height is not None else MODEL_CONFIG["FRAME_HEIGHT"]
        self.cap = None
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.thread = None

    def start(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {self.camera_index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.running = True
        self.thread = threading.Thread(target=self._update_loop, daemon=True)
        self.thread.start()

    def _update_loop(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame
        self.release()

    def read(self) -> Optional["numpy.ndarray"]:
        import numpy as np
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        self.release()

    def release(self):
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        self.cap = None
