"""Configuration management for Eye Reader (~/.eyereader/config.json)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DATA_DIR = Path.home() / ".eyereader"
CONFIG_PATH = DATA_DIR / "config.json"
LOG_PATH = DATA_DIR / "eyereader.log"
MODEL_PATH = DATA_DIR / "gaze_model.npz"
SAMPLES_PATH = DATA_DIR / "samples.npz"
LOCK_PATH = DATA_DIR / "running.lock"
CHECKS_DIR = DATA_DIR / "checks"
GESTURES_DIR = DATA_DIR / "gestures"
VOICES_DIR = DATA_DIR / "voices"

DEFAULT_CONFIG: dict[str, Any] = {
    "camera": {
        "index": -1,
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "low_light": "auto",
    },
    "eye": {
        "refine_pupil": True,
        "glare_threshold": 0.25,
        "glasses": "auto",
        "appearance_model": True,
    },
    "blink": {
        "close_threshold": 0.5,
        "open_threshold": 0.32,
        "require_both_eyes": True,
        "min_closed_ms": 40,
        "max_closed_ms": 450,
        "max_gap_ms": 600,
        "blinks_required": 3,
        "refractory_ms": 1200,
        "adaptive": True,
        "long_close_toggle": True,
        "long_close_min_ms": 700,
        "long_close_max_ms": 2500,
    },
    "gaze": {
        "ridge_alpha": 1.0,
        "poly_degree": 2,
        "auto_select": True,
        "filter_min_cutoff": 0.5,
        "filter_beta": 0.004,
        "fixation_velocity_px_s": 900,
        "drift_correction": True,
        "recenter_on_start": True,
        "learn_while_reading": True,
        "freeze_after_blink_ms": 150,
    },
    "calibration": {
        "grid": 5,
        "margin": 0.06,
        "settle_ms": 650,
        "collect_ms": 1000,
        "pursuit_s": 20.0,
        "pursuit_speed_px_s": 170,
        "validation_points": 9,
        "posture_rounds": True,
        "posture_points": 5,
        "read_along_s": 26.0,
        "read_along_wps": 2.6,
        "learn_from_clicks": True,
    },
    "target": {
        "read_mode": "from_word",
        "max_snap_px": 120,
        "dwell_ms": 450,
        "restart_dwell_ms": 800,
        "idle_dwell_ms": 900,
        "use_accessibility": True,
        "start_at": "sentence",
        "continue_next": True,
        "resync_ahead_words": 7,
        "resync_behind_words": 4,
        "resync_dwell_ms": 600,
        "stick_margin_px": 12,
        "reread_cooldown_s": 8.0,
    },
    "overlay": {
        "focus": "word",
        "follow": "eyes",
        "dim_alpha": 0.25,
        "padding_px": 4,
        "corner_radius": 6,
        "animate": 0.55,
        "show_gaze_dot": False,
        "caption": True,
        "light_ring": "auto",
    },
    "ocr": {
        "interval_s": 1.0,
        "fast": False,
        "min_confidence": 0.3,
        "capture_mode": "auto",
    },
    "speech": {
        "engine": "auto",
        "kokoro_voice": "af_heart",
        "speed": 1.0,
        "follow_pace": True,
        "max_pace": 1.6,
        "rate_wpm": 190,
        "voice": "",
        "slash_style": "divided",
        "date_order": "mdy",
    },
    "scroll": {
        "gaze": False,
        "gaze_zone": 0.08,
        "gaze_dwell_ms": 700,
        "gaze_max_speed": 900,
        "auto_follow": True,
        "auto_follow_at": 0.8,
        "auto_follow_to": 0.3,
        "hand": True,
        "hand_mode": "stroke",
        "point_gain": 3000,
        "stroke_min_speed": 1.2,
        "stroke_ratio": 1.25,
        "stroke_gain": 140,
        "stroke_hysteresis": 0.3,
        "point_engage_ms": 300,
        "finger_deadband": 0.025,
        "finger_requires_point": True,
        "drag_gain": 2200,
        "drag_deadband": 0.0025,
        "pinch_finger": "index",
        "dial_px_per_rad": 650,
        "dial_deadband": 0.012,
        "dial_reverse_leeway": 0.5,
        "hand_gain": 4000,
        "hand_deadzone": 0.025,
        "pinch_on": 0.28,
        "pinch_off": 0.4,
        "invert": False,
    },
    "version": 17,
}


def ensure_data_dirs() -> None:
    """Create ~/.eyereader and its subdirectories if they do not exist."""
    for d in (DATA_DIR, CHECKS_DIR, GESTURES_DIR, VOICES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load configuration from disk, merging missing keys from DEFAULT_CONFIG."""
    cfg_path = path or CONFIG_PATH
    if not cfg_path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return copy.deepcopy(DEFAULT_CONFIG)
        return _deep_merge(DEFAULT_CONFIG, raw)
    except Exception:
        return copy.deepcopy(DEFAULT_CONFIG)


def save_config(cfg: dict[str, Any], path: Path | None = None) -> None:
    """Persist configuration JSON atomically."""
    ensure_data_dirs()
    cfg_path = path or CONFIG_PATH
    tmp = cfg_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tmp.replace(cfg_path)
