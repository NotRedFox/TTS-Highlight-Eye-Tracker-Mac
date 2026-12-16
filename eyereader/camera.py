"""Threaded webcam capture with macOS camera selection and low-light enhancement."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("eyereader.camera")


@dataclass
class CameraInfo:
    index: int
    name: str
    width: int
    height: int


def list_cameras(max_index: int = 4) -> list[CameraInfo]:
    """Probe available OpenCV video capture devices."""
    found: list[CameraInfo] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            name = "FaceTime HD Camera" if idx == 0 else f"Camera {idx}"
            found.append(CameraInfo(index=idx, name=name, width=w, height=h))
            cap.release()
    return found


def _enhance_low_light(frame_bgr: np.ndarray) -> np.ndarray:
    """Apply gentle LAB CLAHE brightening when frame luma is low."""
    luma = float(frame_bgr[:, :, 1].mean())
    if luma >= 75.0:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = cv2.merge([clahe.apply(l_chan), a_chan, b_chan])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


class CameraStream:
    """Background capture thread returning the latest frame with FPS tracking."""

    def __init__(
        self,
        index: int = -1,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        low_light: str = "auto",
    ):
        self.requested_index = index
        self.width = width
        self.height = height
        self.target_fps = fps
        self.low_light = low_light

        self.camera_name: str = ""
        self.actual_size: tuple[int, int] = (0, 0)
        self.fps: float = 0.0

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_ts: float = 0.0

    def start(self) -> None:
        cams = list_cameras()
        if not cams:
            raise RuntimeError(
                "No webcam found. Check System Settings -> Privacy & Security -> Camera."
            )
        log.info("cameras: %s", ", ".join(f"{c.index}={c.name}" for c in cams))
        chosen = cams[0]
        if self.requested_index >= 0:
            for c in cams:
                if c.index == self.requested_index:
                    chosen = c
                    break
        self.camera_name = chosen.name
        log.info("using %s (index %d)", chosen.name, chosen.index)

        cap = cv2.VideoCapture(chosen.index, cv2.CAP_AVFOUNDATION)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera index {chosen.index}")

        self._cap = cap
        self.actual_size = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="eyereader-camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self._cap is not None
        frames = 0
        t0 = time.monotonic()
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            if self.low_light == "auto":
                frame = _enhance_low_light(frame)
            now = time.monotonic()
            with self._lock:
                self._frame = frame
                self._frame_ts = now
            frames += 1
            elapsed = now - t0
            if elapsed >= 1.0:
                self.fps = frames / elapsed
                frames = 0
                t0 = now

    def read(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._frame_ts

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
