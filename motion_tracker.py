import cv2
import numpy as np
from collections import deque
from .model_config import MODEL_CONFIG
from typing import Dict

class MotionTracker:
    def __init__(self, debug: bool = False):
        self.prev_gray = None
        self.flow_history = deque(maxlen=MODEL_CONFIG["FLOW_HISTORY"])
        self.debug = debug

    def detect(self, frame) -> Dict:
        res = {"moving": False, "diff_motion": False, "flow_mean": 0.0}
        if frame is None:
            return res
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (7, 7), 0)

        if self.prev_gray is None:
            self.prev_gray = gray_blur
            return res

        # frame difference
        frame_diff = cv2.absdiff(self.prev_gray, gray_blur)
        _, thresh = cv2.threshold(frame_diff, MODEL_CONFIG["MOTION_DIFF_THRESHOLD"], 255, cv2.THRESH_BINARY)
        motion_pixels = cv2.countNonZero(thresh)
        diff_motion = motion_pixels > MODEL_CONFIG["MOTION_AREA_THRESHOLD"]

        # dense optical flow
        flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray_blur,
                                            None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mean_flow = float(np.mean(mag))
        self.flow_history.append(mean_flow)
        avg_flow = float(np.mean(self.flow_history)) if len(self.flow_history) > 0 else mean_flow

        moving = (diff_motion and avg_flow > MODEL_CONFIG["FLOW_MAG_THRESHOLD"]) or (avg_flow > MODEL_CONFIG["FLOW_MAG_THRESHOLD"] * 1.5)

        res.update({
            "moving": bool(moving),
            "diff_motion": bool(diff_motion),
            "flow_mean": float(avg_flow),
            "motion_pixels": int(motion_pixels)
        })

        if self.debug:
            print(f"[motion] pixels={motion_pixels} diff={diff_motion} mean_flow={mean_flow:.3f} avg={avg_flow:.3f} moving={moving}")

        self.prev_gray = gray_blur
        return res
