from pathlib import Path

MODEL_CONFIG = {
    # Camera
    "CAMERA_INDEX": 0,
    "FRAME_WIDTH": 640,
    "FRAME_HEIGHT": 360,
    "FPS": 20,

    # Card detection / image preproc
    "CROP_SCALE": 0.5,  # scale frames for faster processing
    "MIN_CARD_AREA": 2000,

    # Color detection
    "KMEANS_CLUSTERS": 3,
    "DOMINANT_COLOR_RATIO": 0.06,

    # Motion detection
    "MOTION_DIFF_THRESHOLD": 25,
    "MOTION_AREA_THRESHOLD": 1500,
    "FLOW_MAG_THRESHOLD": 1.2,
    "FLOW_HISTORY": 4,

    # Files
    "PROFILES_PATH": Path(__file__).parent / "color_profiles.json",
}
