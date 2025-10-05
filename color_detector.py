import cv2
import numpy as np
from typing import Dict, Optional, Tuple
from .utils import resize_frame, kmeans_dominant_color, rgb_to_hsv, hsv_name_from_pixel
from .model_config import MODEL_CONFIG

class ColorDetector:
    """
    Detects dominant color on a frame. Attempts:
      1) crop center area -> kmeans dominant color
      2) map dominant RGB to HSV name via ranges
      3) fallback to average HSV name
    Returns a dict with results.
    """

    def __init__(self, debug: bool = False):
        self.debug = debug

    def _center_crop(self, frame: np.ndarray, scale: float = None) -> np.ndarray:
        if scale is None:
            scale = MODEL_CONFIG.get("CROP_SCALE", 0.5)
        h, w = frame.shape[:2]
        cw, ch = int(w * scale), int(h * scale)
        x0 = (w - cw) // 2
        y0 = (h - ch) // 2
        return frame[y0:y0+ch, x0:x0+cw]

    def detect(self, frame: np.ndarray) -> Dict:
        if frame is None:
            return {"ok": False}
        # speed: work on scaled frame
        small = resize_frame(frame, width=int(MODEL_CONFIG["FRAME_WIDTH"] * MODEL_CONFIG.get("CROP_SCALE", 0.5)))
        crop = self._center_crop(small, scale=1.0)  # already scaled
        try:
            (r, g, b), ratio = kmeans_dominant_color(crop, k=MODEL_CONFIG["KMEANS_CLUSTERS"])
        except Exception as e:
            if self.debug:
                print("kmeans error:", e)
            return {"ok": False, "error": str(e)}

        hsv = rgb_to_hsv((r, g, b))
        name = hsv_name_from_pixel(hsv)
        method = "kmeans+hsv_map" if name else "kmeans+avg_hsv"

        if not name:
            # fallback to average HSV over crop
            hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            h_mean = int(np.mean(hsv_crop[:, :, 0]))
            s_mean = int(np.mean(hsv_crop[:, :, 1]))
            v_mean = int(np.mean(hsv_crop[:, :, 2]))
            name = hsv_name_from_pixel((h_mean, s_mean, v_mean))

        result = {
            "ok": True,
            "rgb": (r, g, b),
            "dominant_ratio": float(ratio),
            "hsv": hsv,
            "name": name,
            "method": method,
            "crop": crop  # BGR patch (small) for UI or saving if needed
        }
        return result
