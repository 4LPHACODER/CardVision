import time
import base64
from typing import Dict, Generator, Optional
from .camera_stream import CameraStream
from .color_detector import ColorDetector
from .motion_tracker import MotionTracker
from .color_profile import ColorProfileManager
from .data_manager import load_profiles, save_profiles
from .model_config import MODEL_CONFIG
import cv2

class AICore:
    """
    High-level orchestrator combining camera, color detection, motion tracking,
    and color profiles. Provides:
      - analyze(): one-shot dict result
      - analysis_generator(interval): yields continuous results (frame as base64, detection)
    """

    def __init__(self, camera_index: int = None, debug: bool = False):
        self.camera = CameraStream(camera_index=camera_index or MODEL_CONFIG["CAMERA_INDEX"],
                                   width=MODEL_CONFIG["FRAME_WIDTH"], height=MODEL_CONFIG["FRAME_HEIGHT"])
        self.color_detector = ColorDetector(debug=debug)
        self.motion_tracker = MotionTracker(debug=debug)
        self.debug = debug
        self._running = False

        # load profiles
        raw = load_profiles()
        self.profiles = ColorProfileManager(initial=raw)

        # start camera immediately
        self.camera.start()

    def _frame_to_jpeg_b64(self, frame) -> str:
        if frame is None:
            return ""
        ret, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ret:
            return ""
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def analyze(self) -> Dict:
        frame = self.camera.read()
        if frame is None:
            return {"ok": False, "reason": "no_frame"}
        color_res = self.color_detector.detect(frame)
        motion_res = self.motion_tracker.detect(frame)
        closest = self.profiles.find_closest(color_res["rgb"]) if color_res.get("rgb") else None
        out = {
            "ok": True,
            "timestamp": time.time(),
            "color": color_res,
            "motion": motion_res,
            "closest_profile": {"name": closest[0], "distance": closest[1]} if closest else None,
            "frame_b64": self._frame_to_jpeg_b64(frame),
        }
        return out

    def analysis_generator(self, interval: float = 0.08) -> Generator[Dict, None, None]:
        self._running = True
        try:
            while self._running:
                res = self.analyze()
                yield res
                time.sleep(interval)
        finally:
            self.stop()

    def add_profile(self, name: str, rgb: tuple):
        self.profiles.add_profile(name, rgb)
        save_profiles(self.profiles.list_profiles())

    def remove_profile(self, name: str):
        self.profiles.remove_profile(name)
        save_profiles(self.profiles.list_profiles())

    def list_profiles(self):
        return self.profiles.list_profiles()

    def stop(self):
        self._running = False
        try:
            self.camera.stop()
        except Exception:
            pass

    def __del__(self):
        self.stop()
