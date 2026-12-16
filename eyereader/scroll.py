"""Hand-gesture scrolling (MediaPipe HandLandmarker) and optional gaze-edge scrolling."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("eyereader.scroll")


def emit_scroll_pixels(delta_y: float) -> None:
    """Inject a smooth vertical scroll wheel event on macOS via Quartz."""
    if sys.platform != "darwin" or abs(delta_y) < 1.0:
        return
    try:
        import Quartz

        ev = Quartz.CGEventCreateScrollWheelEvent(
            None, Quartz.kCGScrollEventUnitPixel, 1, int(round(delta_y))
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
    except Exception as exc:
        log.debug("scroll event failed: %s", exc)


class HandScroller:
    """Detects vertical index-finger strokes via MediaPipe HandLandmarker to scroll pages."""

    def __init__(
        self,
        model_path: Path,
        gain: float = 140.0,
        deadband: float = 0.025,
        invert: bool = False,
    ):
        self.model_path = model_path
        self.gain = float(gain)
        self.deadband = float(deadband)
        self.invert = bool(invert)
        self._landmarker: Any = None
        self._mp: Any = None
        self._prev_y: float | None = None

    def start(self) -> bool:
        if not self.model_path.exists():
            return False
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            self._mp = mp
            opts = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=1,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(opts)
            return True
        except Exception as exc:
            log.warning("HandLandmarker unavailable: %s", exc)
            return False

    def update(self, frame_bgr: np.ndarray) -> float:
        """Process a frame and return vertical scroll pixels to emit (0 if idle)."""
        if self._landmarker is None:
            return 0.0
        rgb = frame_bgr[:, :, ::-1].copy()
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_img)
        if not res.hand_landmarks:
            self._prev_y = None
            return 0.0

        lms = res.hand_landmarks[0]
        # Index finger tip (8) vs index MCP (5) — require pointing upward/extended
        tip = lms[8]
        pip = lms[6]
        if tip.y > pip.y:
            self._prev_y = None
            return 0.0

        y = float(tip.y)
        if self._prev_y is None:
            self._prev_y = y
            return 0.0

        dy = y - self._prev_y
        self._prev_y = y
        if abs(dy) < self.deadband:
            return 0.0

        pixels = dy * self.gain * (-1.0 if self.invert else 1.0)
        emit_scroll_pixels(pixels)
        return pixels

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
