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

# --- Configuration constants ---
MODEL_WIDTH = 640
MODEL_HEIGHT = 360
CAM_INDICES_TO_TRY = list(range(0, 6))
PROFILES_PATH = Path(__file__).parent / "color_profiles.json"
TIMER_PERIOD = 0.05  # seconds (ui update interval)
MIN_CONTOUR_AREA_DEFAULT = 800
MOTION_THRESHOLD_DEFAULT = 5000

# HSV ranges for colors including white (default)
DEFAULT_COLOR_RANGES = {
    "red": [([0, 120, 70], [10, 255, 255]), ([170, 120, 70], [180, 255, 255])],
    "green": [([36, 50, 50], [85, 255, 255])],
    "blue": [([90, 50, 50], [140, 255, 255])],
    "yellow": [([15, 100, 100], [35, 255, 255])],
    "white": [([0, 0, 200], [180, 30, 255])]
}

# Colors for drawing boxes (BGR tuples)
DRAW_COLORS = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "yellow": (0, 255, 255),
    "white": (255, 255, 255),
}

# --- Utilities ---
def _frame_to_base64(frame: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def find_available_cameras(max_index=5, timeout=0.5) -> List[int]:
    found = []
    for i in range(0, max_index + 1):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0)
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


def detect_color_boxes(frame: np.ndarray, hsv_ranges: Dict[str, List[Tuple[List[int], List[int]]]],
                       min_contour_area: int) -> List[Tuple[str, Tuple[int, int, int, int]]]:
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
            if area < min_contour_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append((cname, (x, y, w, h)))
    return boxes

# --- App UI + logic ---
def app_ui(page: ft.Page):
    page.title = "CardVision — Color & Motion Detection"
    page.window_width = 1100
    page.window_height = 720
    page.theme_mode = ft.ThemeMode.DARK

    # Controls & UI elements
    img = ft.Image(src_base64="", width=MODEL_WIDTH, height=MODEL_HEIGHT, fit=ft.ImageFit.CONTAIN)

    status_chip = ft.Chip(label="Stopped", icon=ft.icons.VIDEOCAM_OFF, bgcolor=ft.colors.GREY_800)
    fps_text = ft.Text("FPS: -", size=13)
    camera_dropdown = ft.Dropdown(label="Camera", width=160, options=[])
    refresh_btn = ft.IconButton(ft.icons.REFRESH, tooltip="Refresh cameras")
    start_btn = ft.ElevatedButton("Start", width=120)
    stop_btn = ft.ElevatedButton("Stop", width=120, disabled=True)
    snapshot_btn = ft.ElevatedButton("Snapshot", width=120, disabled=True)
    save_btn = ft.ElevatedButton("Save Last Frame", width=160, disabled=True)

    detected_list = ft.ListView(expand=True, spacing=6, padding=10)
    legend_cards = ft.Column()
    logs = ft.TextField(value="", multiline=True, expand=True, text_style=ft.TextStyle(font_family="monospace", size=12))

    min_area_slider = ft.Slider(min=100, max=5000, divisions=49, label="Min contour area", value=MIN_CONTOUR_AREA_DEFAULT)
    motion_threshold_slider = ft.Slider(min=100, max=50000, divisions=100, label="Motion threshold", value=MOTION_THRESHOLD_DEFAULT)
    sensitivity_field = ft.Dropdown(label="Camera APIMode", width=200, options=[ft.dropdown.Option("DShow"), ft.dropdown.Option("Default")], value="Default")
    theme_switch = ft.Switch(label="Light Theme", value=False)

    # State variables for threads/frames
    cam_cap: Optional[cv2.VideoCapture] = None
    cam_lock = threading.Lock()
    latest_frame_b64: Dict[str, Optional[str]] = {"b64": None}
    latest_frame_np: Dict[str, Optional[np.ndarray]] = {"frame": None}
    latest_detection: Dict[str, Optional[dict]] = {"res": None}
    stop_flag = threading.Event()
    fps_meter = {"last_time": time.time(), "frames": 0, "fps": 0.0}
    prev_frame_gray: Optional[np.ndarray] = None
    hsv_ranges = {}

    # Load color profiles from JSON (fallback to DEFAULT_COLOR_RANGES)
    def load_profiles():
        nonlocal hsv_ranges
        try:
            if PROFILES_PATH.exists():
                with open(PROFILES_PATH, "r") as f:
                    hsv_ranges = json.load(f)
            else:
                hsv_ranges = DEFAULT_COLOR_RANGES.copy()
                with open(PROFILES_PATH, "w") as f:
                    json.dump(hsv_ranges, f, indent=2)
        except Exception as e:
            hsv_ranges = DEFAULT_COLOR_RANGES.copy()
            logs.value += f"[ProfileLoadError] {e}\n"
        build_legend()

    def build_legend():
        # Build small legend cards showing color name + sample box
        legend_cards.controls.clear()
        for name in hsv_ranges.keys():
            color = DRAW_COLORS.get(name, (200, 200, 200))
            # convert BGR->RGB for hex
            r, g, b = color[2], color[1], color[0]
            hexcol = "#{:02x}{:02x}{:02x}".format(r, g, b)
            legend_cards.controls.append(
                ft.Row([
                    ft.Container(ft.Text(name.capitalize()), padding=6),
                    ft.Container(width=24, height=16, bgcolor=hexcol, border_radius=4),
                ], alignment=ft.MainAxisAlignment.START)
            )
        page.update()

    def refresh_camera_list(_e=None):
        cams = find_available_cameras(max_index=5)
        if not cams:
            cams = CAM_INDICES_TO_TRY
        camera_dropdown.options = [ft.dropdown.Option(str(i)) for i in cams]
        camera_dropdown.value = str(cams[0]) if cams else "0"
        page.update()

    def camera_loop(index: int):
        nonlocal cam_cap, prev_frame_gray
        try:
            backend = cv2.CAP_DSHOW if sensitivity_field.value == "DShow" and hasattr(cv2, "CAP_DSHOW") else 0
            cap = cv2.VideoCapture(index, backend)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, MODEL_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, MODEL_HEIGHT)
        except Exception as e:
            logs.value += f"[CameraOpenError] {e}\n"
            return

        with cam_lock:
            cam_cap = cap

        local_prev_gray = None
        while not stop_flag.is_set():
            try:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.02)
                    continue

                # Resize to model size if not exact
                if frame.shape[1] != MODEL_WIDTH or frame.shape[0] != MODEL_HEIGHT:
                    frame = cv2.resize(frame, (MODEL_WIDTH, MODEL_HEIGHT))

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # detect color boxes
                min_area = int(min_area_slider.value)
                boxes = detect_color_boxes(frame, hsv_ranges, min_contour_area=min_area)

                motion_per_color = {}
                for cname, (x, y, w, h) in boxes:
                    # clamp ROI inside frame
                    y0, y1 = max(0, y), min(frame.shape[0], y + h)
                    x0, x1 = max(0, x), min(frame.shape[1], x + w)
                    roi_gray = gray[y0:y1, x0:x1]
                    motion_status = "—"
                    if local_prev_gray is not None and roi_gray.size != 0:
                        # make sure shapes fit
                        prev_roi = local_prev_gray[y0:y1, x0:x1]
                        if prev_roi.shape == roi_gray.shape:
                            diff = cv2.absdiff(prev_roi, roi_gray)
                            motion_pixels = np.sum(diff > 25)
                            motion_status = "Moving" if motion_pixels > int(motion_threshold_slider.value) else "Still"
                    motion_per_color[cname] = motion_status
                    # draw rectangle + text
                    color_bgr = DRAW_COLORS.get(cname, (255, 255, 255))
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color_bgr, 2)
                    cv2.putText(frame, f"{cname} ({motion_status})", (x, max(12, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bgr, 2)

                # first detected color for sample RGB
                detection_info = {"boxes": boxes, "timestamp": time.time(), "motion_per_color": motion_per_color}
                if boxes:
                    cname, (x, y, w, h) = boxes[0]
                    cx, cy = x + w // 2, y + h // 2
                    cx = max(0, min(frame.shape[1] - 1, cx))
                    cy = max(0, min(frame.shape[0] - 1, cy))
                    b, g, r = map(int, frame[cy, cx])
                    detection_info["rgb"] = (r, g, b)
                    detection_info["detected_color_name"] = cname
                else:
                    detection_info["rgb"] = None
                    detection_info["detected_color_name"] = None

                latest_detection["res"] = detection_info
                latest_frame_b64["b64"] = _frame_to_base64(frame)
                latest_frame_np["frame"] = frame.copy()

                # FPS meter
                fps_meter["frames"] += 1
                now = time.time()
                if now - fps_meter["last_time"] >= 1.0:
                    fps_meter["fps"] = fps_meter["frames"] / (now - fps_meter["last_time"])
                    fps_meter["frames"] = 0
                    fps_meter["last_time"] = now

                local_prev_gray = gray
                time.sleep(0.01)
            except Exception as e:
                logs.value += f"[CameraLoopError] {e}\n"
                time.sleep(0.05)

        try:
            cap.release()
        except Exception:
            pass

    def ui_updater():
        while not stop_flag.is_set():
            try:
                b64 = latest_frame_b64.get("b64")
                if b64:
                    img.src_base64 = b64
                res = latest_detection.get("res")
                if res:
                    # update detection list (simple)
                    detected_list.controls.clear()
                    for cname, (x, y, w, h) in res.get("boxes", []):
                        motion = res.get("motion_per_color", {}).get(cname, "—")
                        detected_list.controls.append(ft.Text(f"{cname}: bbox=({x},{y},{w},{h}) | {motion}"))
                    # labels
                    if res.get("detected_color_name"):
                        status_chip.label = f"Running — {res.get('detected_color_name')}"
                        status_chip.icon = ft.icons.VIDEOCAM
                        status_chip.bgcolor = ft.colors.GREEN_700
                    else:
                        status_chip.label = "Running — No color"
                        status_chip.icon = ft.icons.VIDEOCAM
                        status_chip.bgcolor = ft.colors.ORANGE_700

                    rgb = res.get("rgb")
                    rgb_text = f"RGB: {rgb}" if rgb else "RGB: —"
                else:
                    rgb_text = "RGB: —"
                    detected_list.controls.clear()
                    status_chip.label = "Starting..."
                fps_text.value = f"FPS: {fps_meter.get('fps', 0.0):.1f}"
                # update side labels and list
                page.update()
            except Exception as e:
                logs.value += f"[UIUpdaterError] {e}\n"
            time.sleep(TIMER_PERIOD)

    cam_thread: Optional[threading.Thread] = None
    ui_thread = threading.Thread(target=ui_updater, daemon=True)
    ui_thread.start()

    def start_camera(e):
        nonlocal cam_thread
        if cam_thread and cam_thread.is_alive():
            return
        try:
            idx = int(camera_dropdown.value) if camera_dropdown.value is not None else 0
        except Exception:
            idx = 0
        stop_flag.clear()
        cam_thread = threading.Thread(target=camera_loop, args=(idx,), daemon=True)
        cam_thread.start()
        start_btn.disabled = True
        stop_btn.disabled = False
        snapshot_btn.disabled = False
        save_btn.disabled = False
        status_chip.label = f"Initializing (Camera {idx})..."
        status_chip.icon = ft.icons.VIDEOCAM
        status_chip.bgcolor = ft.colors.AMBER_700
        page.update()

    def stop_camera(e):
        stop_flag.set()
        try:
            # allow camera thread to stop gracefully
            if cam_thread and cam_thread.is_alive():
                cam_thread.join(timeout=1.0)
        except Exception:
            pass
        start_btn.disabled = False
        stop_btn.disabled = True
        snapshot_btn.disabled = True
        save_btn.disabled = True
        status_chip.label = "Stopped"
        status_chip.icon = ft.icons.VIDEOCAM_OFF
        status_chip.bgcolor = ft.colors.GREY_800
        page.update()

    def snapshot(e):
        # copy last frame and write to file in working dir with timestamp
        frame = latest_frame_np.get("frame")
        if frame is None:
            logs.value += "[Snapshot] No frame available\n"
            page.update()
            return
        fname = Path.cwd() / f"snapshot_{int(time.time())}.jpg"
        try:
            cv2.imwrite(str(fname), frame)
            logs.value += f"[Snapshot] Saved {fname}\n"
        except Exception as ex:
            logs.value += f"[SnapshotError] {ex}\n"
        page.update()

    def save_last(e):
        # Save last frame as chosen filename via simple incremental name
        frame = latest_frame_np.get("frame")
        if frame is None:
            logs.value += "[Save] No frame available\n"
            page.update()
            return
        fname = Path.cwd() / f"lastframe_{int(time.time())}.jpg"
        try:
            cv2.imwrite(str(fname), frame)
            logs.value += f"[Save] Saved {fname}\n"
        except Exception as ex:
            logs.value += f"[SaveError] {ex}\n"
        page.update()

    # Wire up buttons
    start_btn.on_click = start_camera
    stop_btn.on_click = stop_camera
    refresh_btn.on_click = lambda e: refresh_camera_list()
    snapshot_btn.on_click = snapshot
    save_btn.on_click = save_last

    def on_theme_change(e):
        page.theme_mode = ft.ThemeMode.LIGHT if theme_switch.value else ft.ThemeMode.DARK
        page.update()

    theme_switch.on_change = on_theme_change

    # Initial load
    load_profiles()
    refresh_camera_list()

    # Build UI layout
    controls = ft.Column([
        ft.Row([camera_dropdown, refresh_btn, fps_text]),
        ft.Row([start_btn, stop_btn, snapshot_btn, save_btn]),
        ft.Divider(height=4),
        min_area_slider,
        motion_threshold_slider,
        sensitivity_field,
        ft.Row([theme_switch, status_chip]),
        ft.Divider(),
        ft.Text("Detected objects", weight=ft.FontWeight.BOLD),
        ft.Container(detected_list, height=160),
        ft.Divider(),
        ft.Text("Legend", weight=ft.FontWeight.BOLD),
        legend_cards,
        ft.Divider(),
        ft.Text("Logs", weight=ft.FontWeight.BOLD),
        ft.Container(logs, padding=6, height=140)
    ], width=360, scroll=ft.ScrollMode.AUTO)

    video_panel = ft.Column([
        ft.Card(ft.Container(img, padding=10), elevation=2),
        ft.Row([ft.Text("Status:", size=13), status_chip, ft.Container(width=12), ft.Text(" "), ft.Text(" "), ft.Text("")]),
    ], expand=True)

    page.add(
        ft.Row([
            controls,
            ft.VerticalDivider(width=8),
            video_panel
        ], expand=True)
    )

    # on_close stop threads
    page.on_close = lambda e: stop_flag.set()


if __name__ == "__main__":
    ft.app(target=app_ui, assets_dir=str(Path(__file__).parent))
