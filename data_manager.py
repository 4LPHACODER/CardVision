import json
from typing import Dict, Tuple
from .model_config import MODEL_CONFIG
from pathlib import Path

_PROFILES_PATH = Path(MODEL_CONFIG["PROFILES_PATH"])

def load_profiles() -> Dict[str, Tuple[int,int,int]]:
    if not _PROFILES_PATH.exists():
        return {}
    try:
        with open(_PROFILES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        # ensure tuple ints
        return {k: tuple(int(x) for x in v) for k, v in data.items()}
    except Exception:
        return {}

def save_profiles(profiles: Dict[str, Tuple[int,int,int]]):
    try:
        _PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_PROFILES_PATH, "w", encoding="utf-8") as f:
            json.dump({k: list(v) for k,v in profiles.items()}, f, indent=2)
    except Exception as e:
        raise
