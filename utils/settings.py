"""
settings.py — Persistent settings stored in data/settings.json.

Enhancements over v1:
  - Typed getter helpers (get_int, get_float, get_bool)
  - Export / import settings as JSON string
  - Validation on set() for known keys
"""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("FaceGuard.Settings")

SETTINGS_FILE = Path("data/settings.json")

DEFAULTS: dict = {
    "lock_delay_seconds": 5,
    "match_tolerance": 0.50,
    "camera_index": 0,
    "scan_interval_ms": 500,
    "grace_frames": 2,
    "start_minimized": False,
    "log_level": "INFO",
    "enroll_samples_needed": 5,
    "liveness_threshold": 0.15,
    "shoulder_surf_alert": True,   # NEW: warn when extra faces in view
    "theme": "dark",               # NEW: dark / light
}

_INT_KEYS   = {"lock_delay_seconds", "camera_index", "scan_interval_ms",
               "grace_frames", "enroll_samples_needed"}
_FLOAT_KEYS = {"match_tolerance", "liveness_threshold"}
_BOOL_KEYS  = {"start_minimized", "shoulder_surf_alert"}


class Settings:
    def __init__(self):
        self._data: dict = {}
        self.load()

    def load(self):
        if SETTINGS_FILE.exists():
            try:
                with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                self._data = {**DEFAULTS, **saved}
                logger.debug("Settings loaded.")
                return
            except Exception as e:
                logger.warning(f"Could not read settings: {e}")
        self._data = dict(DEFAULTS)

    def save(self):
        SETTINGS_FILE.parent.mkdir(exist_ok=True)
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2)
            logger.debug("Settings saved.")
        except Exception as e:
            logger.warning(f"Could not save settings: {e}")

    def get(self, key: str, fallback: Any = None) -> Any:
        return self._data.get(key, DEFAULTS.get(key, fallback))

    def get_int(self, key: str, fallback: int = 0) -> int:
        return int(self.get(key, fallback))

    def get_float(self, key: str, fallback: float = 0.0) -> float:
        return float(self.get(key, fallback))

    def get_bool(self, key: str, fallback: bool = False) -> bool:
        return bool(self.get(key, fallback))

    def set(self, key: str, value: Any):
        # Basic type coercion for known keys
        if key in _INT_KEYS:
            value = int(value)
        elif key in _FLOAT_KEYS:
            value = float(value)
        elif key in _BOOL_KEYS:
            value = bool(value)
        self._data[key] = value
        self.save()

    def reset(self):
        self._data = dict(DEFAULTS)
        self.save()

    def export_json(self) -> str:
        return json.dumps(self._data, indent=2)

    def import_json(self, json_str: str):
        try:
            incoming = json.loads(json_str)
            self._data = {**DEFAULTS, **incoming}
            self.save()
        except Exception as e:
            logger.warning(f"Settings import failed: {e}")
