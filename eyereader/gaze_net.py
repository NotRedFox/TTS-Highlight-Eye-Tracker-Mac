"""Optional ONNX appearance-based gaze network (ETH-XGaze ResNet18 / MobileOne-S0)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import DATA_DIR

log = logging.getLogger("eyereader.gaze_net")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class GazeNetwork:
    """Runs a pretrained ONNX gaze network on a cropped face ROI to augment landmark features."""

    CANDIDATE_MODELS = (
        "eth_xgaze_resnet18_v2.onnx",
        "mobileone_s0_gaze.onnx",
    )

    def __init__(self, model_path: Path | None = None):
        self.model_path = model_path or self._find_model()
        self._session: Any = None
        self._input_name: str = ""
        self._input_hw: tuple[int, int] = (224, 224)
        self._nchw: bool = True

    @classmethod
    def _find_model(cls) -> Path | None:
        for name in cls.CANDIDATE_MODELS:
            p = DATA_DIR / name
            if p.exists():
                return p
        return None

    @property
    def available(self) -> bool:
        return self.model_path is not None and self.model_path.exists()

    def load(self) -> bool:
        if not self.available:
            return False
        try:
            import onnxruntime as ort

            providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            avail = ort.get_available_providers()
            chosen = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(self.model_path), providers=chosen)
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            shape = inp.shape
            if len(shape) == 4:
                if shape[1] == 3:
                    self._nchw = True
                    h = int(shape[2]) if isinstance(shape[2], int) else 224
                    w = int(shape[3]) if isinstance(shape[3], int) else 224
                else:
                    self._nchw = False
                    h = int(shape[1]) if isinstance(shape[1], int) else 224
                    w = int(shape[2]) if isinstance(shape[2], int) else 224
                self._input_hw = (h, w)
            log.info("loaded gaze network %s (%s)", self.model_path.name, chosen[0])
            return True
        except Exception as exc:
            log.warning("gaze network unavailable (%s); falling back to landmarks only", exc)
            self._session = None
            return False

    def predict(self, frame_bgr: np.ndarray, face_bbox: tuple[int, int, int, int]) -> np.ndarray | None:
        """Return a flat float64 vector of gaze predictions/embeddings for the face ROI."""
        if self._session is None:
            return None
        x1, y1, x2, y2 = face_bbox
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        h, w = self._input_hw
        rgb = cv2.cvtColor(cv2.resize(crop, (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor = np.transpose(norm, (2, 0, 1))[None, ...] if self._nchw else norm[None, ...]

        outputs = self._session.run(None, {self._input_name: tensor})
        if not outputs:
            return None
        vec = np.concatenate([np.asarray(o, dtype=np.float64).reshape(-1) for o in outputs])
        # Keep compact if a model outputs high-dim embeddings
        return vec[:16]
