"""Unified gaze + blink + optional hand-scroll tracker running over the webcam stream."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .camera import CameraStream
from .config import DATA_DIR
from .features import FaceLandmarkDetector, FaceObservation
from .filters import BlinkDetector, BlinkEvent, OneEuroFilter2D
from .gaze_model import GazeModel
from .gaze_net import GazeNetwork
from .scroll import HandScroller

log = logging.getLogger("eyereader.tracker")


@dataclass
class GazeFrame:
    timestamp: float
    x: float
    y: float
    is_fixation: bool
    obs: FaceObservation
    feature_vec: np.ndarray
    blink_event: BlinkEvent | None = None
    scroll_px: float = 0.0


class GazeTracker:
    """Combines CameraStream, FaceLandmarkDetector, optional GazeNetwork, and GazeModel."""

    def __init__(self, cfg: dict[str, Any], model: GazeModel | None = None):
        self.cfg = cfg
        self.model = model
        cam_cfg = cfg["camera"]
        self.camera = CameraStream(
            index=cam_cfg["index"],
            width=cam_cfg["width"],
            height=cam_cfg["height"],
            fps=cam_cfg["fps"],
            low_light=cam_cfg["low_light"],
        )
        self.face = FaceLandmarkDetector(DATA_DIR / "face_landmarker.task")
        self.gaze_net = GazeNetwork() if cfg["eye"].get("appearance_model", True) else None
        self.use_gaze_net = False

        gcfg = cfg["gaze"]
        self.filter = OneEuroFilter2D(
            min_cutoff=gcfg["filter_min_cutoff"],
            beta=gcfg["filter_beta"],
            fixation_velocity_px_s=gcfg["fixation_velocity_px_s"],
        )
        bcfg = cfg["blink"]
        self.blink = BlinkDetector(
            close_threshold=bcfg["close_threshold"],
            open_threshold=bcfg["open_threshold"],
            require_both_eyes=bcfg["require_both_eyes"],
            min_closed_ms=bcfg["min_closed_ms"],
            max_closed_ms=bcfg["max_closed_ms"],
            max_gap_ms=bcfg["max_gap_ms"],
            blinks_required=bcfg["blinks_required"],
            refractory_ms=bcfg["refractory_ms"],
            long_close_toggle=bcfg["long_close_toggle"],
            long_close_min_ms=bcfg["long_close_min_ms"],
            long_close_max_ms=bcfg["long_close_max_ms"],
        )
        scfg = cfg["scroll"]
        self.hand_scroller = (
            HandScroller(
                DATA_DIR / "hand_landmarker.task",
                gain=scfg["stroke_gain"],
                deadband=scfg["finger_deadband"],
                invert=scfg["invert"],
            )
            if scfg.get("hand", False)
            else None
        )
        self._last_good_xy: tuple[float, float] = (0.0, 0.0)

    def start(self, enable_hand: bool = True) -> None:
        self.camera.start()
        log.info(
            "camera: %s, %dx%d",
            self.camera.camera_name,
            self.camera.actual_size[0],
            self.camera.actual_size[1],
        )
        self.face.start()
        if self.gaze_net is not None and self.gaze_net.load():
            self.use_gaze_net = True
            log.info("face gaze network: on (%s)", self.gaze_net.model_path.name if self.gaze_net.model_path else "")
        else:
            log.info("face gaze network: off (landmarks only)")
        if enable_hand and self.hand_scroller is not None:
            self.hand_scroller.start()

    def build_feature_vector(self, frame_bgr: np.ndarray, obs: FaceObservation) -> np.ndarray:
        """Return geometric features, optionally concatenated with ONNX gaze network output."""
        if self.use_gaze_net and self.gaze_net is not None:
            net_vec = self.gaze_net.predict(frame_bgr, obs.face_bbox)
            if net_vec is not None:
                # If a fitted model expects 50 features (landmarks-only), keep dimensions aligned
                if self.model is None or (self.model.mean is not None and self.model.mean.shape[0] != obs.features.shape[0]):
                    return np.concatenate([obs.features, net_vec])
        return obs.features

    def step(self) -> GazeFrame | None:
        """Read one webcam frame, extract features, detect blinks, and predict filtered screen gaze."""
        frame, ts = self.camera.read()
        if frame is None:
            return None
        now = ts or time.monotonic()
        obs = self.face.detect(frame, refine_pupil=self.cfg["eye"].get("refine_pupil", True))
        if obs is None:
            return None

        blink_ev = self.blink.update(obs.left_blink, obs.right_blink, now)
        feat = self.build_feature_vector(frame, obs)

        scroll_px = 0.0
        if self.hand_scroller is not None:
            scroll_px = self.hand_scroller.update(frame)

        freeze_ms = self.cfg["gaze"].get("freeze_after_blink_ms", 150.0)
        if self.model is not None and self.model.is_fitted:
            if self.blink.in_post_blink_freeze(now, freeze_ms):
                gx, gy = self._last_good_xy
                is_fix = True
            else:
                rx, ry = self.model.predict(feat)
                gx, gy, is_fix = self.filter.update(rx, ry, now)
                self._last_good_xy = (gx, gy)
        else:
            gx, gy, is_fix = 0.0, 0.0, False

        return GazeFrame(
            timestamp=now,
            x=gx,
            y=gy,
            is_fixation=is_fix,
            obs=obs,
            feature_vec=feat,
            blink_event=blink_ev,
            scroll_px=scroll_px,
        )

    def stop(self) -> None:
        self.camera.stop()
        self.face.close()
        if self.hand_scroller is not None:
            self.hand_scroller.close()
