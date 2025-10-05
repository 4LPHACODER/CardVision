import cv2
import numpy as np
from typing import Optional, Tuple, List
from .model_config import MODEL_CONFIG

def resize_frame(frame: np.ndarray, width: int = None, height: int = None) -> np.ndarray:
    h, w = frame.shape[:2]
    if width is None and height is None:
        return frame
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    return cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)

def kmeans_dominant_color(image: np.ndarray, k: int = None) -> Tuple[Tuple[int,int,int], float]:
    """
    Returns (rgb_tuple, ratio)
    rgb_tuple: (r, g, b)
    ratio: proportion of pixels of dominant cluster (0..1)
    """
    if k is None:
        k = MODEL_CONFIG["KMEANS_CLUSTERS"]
    data = image.reshape((-1, 3)).astype(np.float32)
    if data.size == 0:
        return (0,0,0), 0.0
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.2)
    attempts = 3
    flags = cv2.KMEANS_PP_CENTERS
    compactness, labels, centers = cv2.kmeans(data, k, None, criteria, attempts, flags)
    labels = labels.flatten()
    unique, counts = np.unique(labels, return_counts=True)
    dominant_idx = unique[np.argmax(counts)]
    dominant_color_bgr = centers[dominant_idx].astype(int)  # BGR
    dominant_ratio = counts.max() / labels.size
    # convert to RGB tuple
    r, g, b = int(dominant_color_bgr[2]), int(dominant_color_bgr[1]), int(dominant_color_bgr[0])
    return (r, g, b), float(dominant_ratio)

def rgb_to_hsv(rgb: Tuple[int,int,int]) -> Tuple[int,int,int]:
    """RGB (0..255) -> HSV in OpenCV scale (H:0..180, S:0..255, V:0..255)"""
    import numpy as np
    bgr = np.uint8([[[rgb[2], rgb[1], rgb[0]]]])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0,0]
    return int(hsv[0]), int(hsv[1]), int(hsv[2])

# default HSV ranges (OpenCV H:0..180)
DEFAULT_HSV_RANGES = {
    "RED": [([0, 80, 50], [10, 255, 255]), ([170, 80, 50], [180, 255, 255])],
    "GREEN": [([35, 50, 50], [85, 255, 255])],
    "BLUE": [([90, 50, 50], [140, 255, 255])],
    "YELLOW": [([15, 80, 80], [35, 255, 255])],
    "WHITE": [([0, 0, 200], [180, 20, 255])],
    "BLACK": [([0, 0, 0], [180, 255, 40])]
}

def hsv_name_from_pixel(hsv_pixel: Tuple[int,int,int], ranges: dict = None) -> Optional[str]:
    if ranges is None:
        ranges = DEFAULT_HSV_RANGES
    import numpy as np
    h, s, v = hsv_pixel
    px = np.array([h, s, v], dtype=np.uint8)
    for name, ranges_list in ranges.items():
        for low, high in ranges_list:
            low = np.array(low, dtype=np.uint8)
            high = np.array(high, dtype=np.uint8)
            if np.all(px >= low) and np.all(px <= high):
                return name
    return None
