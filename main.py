# CAM_MODEL/main.py
import threading
import time
import json
import base64
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import flet as ft

MODEL_WIDTH = 640
MODEL_HEIGHT = 360
CAM_INDICES_TO_TRY = list(range(0, 6))
PROFILES_PATH = Path(__file__).parent / "color_profiles.json"
TIMER_PERIOD = 0.05  # seconds
MIN_CONTOUR_AREA = 800
MOTION_THRESHOLD = 5000

# HSV ranges for colors including white
DEFAULT_COLOR_RANGES = {
    "red": [([0, 120, 70], [10, 255, 255]), ([170, 120, 70], [180, 255, 255])],
    "green": [([36, 50, 50], [85, 255, 255])],
    "blue": [([90, 50, 50], [140, 255, 255])],
    "yellow": [([15, 100, 100], [35, 255, 255])],
    "white": [([0, 0, 200], [180, 30, 255])]
}

DRAW_COLORS = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "yellow": (0, 255, 255),
    "white": (255, 255, 255),
}

def _frame_to_base64(frame: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def find_available_cameras(max_index=5, timeout=0.5) -> List[int]:
    found = []
    for i in range(0, max_index + 1):
        cap = cv2.VideoCapture(i)
        start = time.time()
        while time.time() - start < timeout and not cap.isOpened():
            time.sleep(0.01)
        if cap.isOpened():
            found.append(i)
            cap.release()
        else:
            try:
                cap.release()
            except Exception:
                pass
    return found


def detect_color_boxes(frame: np.ndarray, hsv_ranges: Dict[str, List[Tuple[List[int], List[int]]]]) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    boxes = []
    if frame is None:
        return boxes
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    for cname, ranges in hsv_ranges.items():
        mask = None
        for low, high in ranges:
            l = np.array(low, dtype=np.uint8)
            h = np.array(high, dtype=np.uint8)
            m = cv2.inRange(hsv, l, h)
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        if mask is None:
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_CONTOUR_AREA:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append((cname, (x, y, w, h)))
    return boxes


def app_ui(page: ft.Page):
    page.title = "CardVision — Color & Motion Detection"
    page.window_width = 1000
    page.window_height = 700
    page.theme_mode = ft.ThemeMode.DARK

    img = ft.Image(src_base64="", width=MODEL_WIDTH, height=MODEL_HEIGHT, fit=ft.ImageFit.CONTAIN)
    status_text = ft.Text("Stopped", size=14, italic=True)
    fps_text = ft.Text("FPS: -", size=14)
    camera_dropdown = ft.Dropdown(label="Camera", width=150, options=[])
    start_btn = ft.ElevatedButton("Start", width=120)
    stop_btn = ft.ElevatedButton("Stop", width=120, disabled=True)
    lbl_detected = ft.Text("Detected: —", size=14)
    lbl_rgb = ft.Text("RGB: —", size=14)
    lbl_motion = ft.Text("Motion Status: —", size=14, color="orange")

    cam_cap: Optional[cv2.VideoCapture] = None
    cam_lock = threading.Lock()
    latest_frame_b64: Dict[str, Optional[str]] = {"b64": None}
    latest_detection: Dict[str, Optional[dict]] = {"res": None}
    stop_flag = threading.Event()
    fps_meter = {"last_time": time.time(), "frames": 0, "fps": 0.0}
    prev_frame_gray: Optional[np.ndarray] = None
    hsv_ranges = DEFAULT_COLOR_RANGES.copy()

    def refresh_camera_list():
        cams = find_available_cameras(max_index=5)
        if not cams:
            cams = CAM_INDICES_TO_TRY
        camera_dropdown.options = [ft.dropdown.Option(str(i)) for i in cams]
        camera_dropdown.value = str(cams[0]) if cams else "0"
        page.update()

    def camera_loop(index: int):
        nonlocal cam_cap, prev_frame_gray
        cap = cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, MODEL_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, MODEL_HEIGHT)
        with cam_lock:
            cam_cap = cap

        while not stop_flag.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion_per_color = {}
            # Detect motion for each color individually
            boxes = detect_color_boxes(frame, hsv_ranges)
            for cname, (x, y, w, h) in boxes:
                roi_gray = gray[y:y+h, x:x+w]
                motion_status = "—"
                if prev_frame_gray is not None:
                    diff = cv2.absdiff(prev_frame_gray[y:y+h, x:x+w], roi_gray)
                    motion_pixels = np.sum(diff > 25)
                    motion_status = "Moving" if motion_pixels > MOTION_THRESHOLD else "Still"
                motion_per_color[cname] = motion_status
                # Draw box + label
                color_bgr = DRAW_COLORS.get(cname, (255, 255, 255))
                cv2.rectangle(frame, (x, y), (x + w, y + h), color_bgr, 2)
                cv2.putText(frame, f"{cname} ({motion_status})", (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 2)

            # Pick first detected color for general UI labels
            detection_info = {"boxes": boxes, "timestamp": time.time(), "motion_per_color": motion_per_color}
            if boxes:
                first = boxes[0]
                cname, (x, y, w, h) = first
                cx, cy = x + w // 2, y + h // 2
                r, g, b = map(int, frame[cy, cx][::-1])
                detection_info["rgb"] = (r, g, b)
                detection_info["detected_color_name"] = cname
            else:
                detection_info["rgb"] = None
                detection_info["detected_color_name"] = None

            latest_detection["res"] = detection_info
            latest_frame_b64["b64"] = _frame_to_base64(frame)

            fps_meter["frames"] += 1
            now = time.time()
            if now - fps_meter["last_time"] >= 1.0:
                fps_meter["fps"] = fps_meter["frames"] / (now - fps_meter["last_time"])
                fps_meter["frames"] = 0
                fps_meter["last_time"] = now

            prev_frame_gray = gray
            time.sleep(0.01)
        cap.release()

    def ui_updater():
        while not stop_flag.is_set():
            b64 = latest_frame_b64.get("b64")
            if b64:
                img.src_base64 = b64
            res = latest_detection.get("res")
            if res:
                lbl_motion.value = "Motion Status: " + ", ".join(
                    f"{c}: {s}" for c, s in res.get("motion_per_color", {}).items()
                )
                lbl_detected.value = f"Detected: {res.get('detected_color_name')}" if res.get("detected_color_name") else "Detected: —"
                lbl_rgb.value = f"RGB: {res.get('rgb')}" if res.get("rgb") else "RGB: —"
            fps_text.value = f"FPS: {fps_meter.get('fps', 0.0):.1f}"
            page.update()
            time.sleep(TIMER_PERIOD)

    cam_thread: Optional[threading.Thread] = None
    ui_thread = threading.Thread(target=ui_updater, daemon=True)
    ui_thread.start()

    def start_camera(e):
        nonlocal cam_thread
        if cam_thread and cam_thread.is_alive():
            return
        stop_flag.clear()
        idx = int(camera_dropdown.value)
        cam_thread = threading.Thread(target=camera_loop, args=(idx,), daemon=True)
        cam_thread.start()
        start_btn.disabled = True
        stop_btn.disabled = False
        status_text.value = f"Running (Camera {idx})"
        page.update()

    def stop_camera(e):
        stop_flag.set()
        if cam_thread and cam_thread.is_alive():
            cam_thread.join(timeout=1.0)
        start_btn.disabled = False
        stop_btn.disabled = True
        status_text.value = "Stopped"
        page.update()

    start_btn.on_click = start_camera
    stop_btn.on_click = stop_camera

    refresh_camera_list()
    page.add(ft.Column([
        img,
        ft.Row([camera_dropdown, start_btn, stop_btn, fps_text, status_text]),
        lbl_detected,
        lbl_rgb,
        lbl_motion
    ]))

    page.on_close = lambda e: stop_flag.set()


if __name__ == "__main__":
    ft.app(target=app_ui)
