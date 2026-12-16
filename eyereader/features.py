"""Facial landmark & iris geometric feature extraction using MediaPipe FaceLandmarker."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("eyereader.features")

# Standard MediaPipe FaceMesh / FaceLandmarker indices
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_IRIS = (468, 469, 470, 471, 472)

RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
RIGHT_IRIS = (473, 474, 475, 476, 477)

NOSE_TIP = 1
CHIN = 152
FOREHEAD = 10
LEFT_CHEEK = 234
RIGHT_CHEEK = 454

LEFT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
RIGHT_EYE_CONTOUR = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)

FEATURE_VERSION = 20


@dataclass
class FaceObservation:
    features: np.ndarray        # 1D geometric feature vector (50,)
    pose: np.ndarray            # (yaw, pitch, roll, cx, cy)
    head_distance: float        # proxy distance from inter-ocular pixel width
    left_blink: float           # [0, 1]
    right_blink: float          # [0, 1]
    light_level: float          # [0, 1] mean luma of face ROI
    glare_score: float          # [0, 1] fraction of saturated pixels in eye ROIs
    face_bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in frame pixels


def _pt(landmarks: Any, idx: int) -> np.ndarray:
    lm = landmarks[idx]
    return np.array([lm.x, lm.y, lm.z], dtype=np.float64)


def _refine_pupil_darkest(gray: np.ndarray, cx_px: float, cy_px: float, radius_px: int) -> tuple[float, float]:
    """Sub-pixel dark-centroid pupil refinement inside an eye crop."""
    h, w = gray.shape[:2]
    r = max(3, int(radius_px))
    x1 = max(0, int(cx_px) - r)
    y1 = max(0, int(cy_px) - r)
    x2 = min(w, int(cx_px) + r + 1)
    y2 = min(h, int(cy_px) + r + 1)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return cx_px, cy_px

    patch = gray[y1:y2, x1:x2].astype(np.float64)
    # Weight darker pixels more strongly while ignoring specular glare
    inv = np.clip(np.percentile(patch, 60) - patch, 0.0, None)
    total = float(inv.sum())
    if total < 1e-6:
        return cx_px, cy_px
    ys, xs = np.mgrid[y1:y2, x1:x2]
    rx = float((xs * inv).sum() / total)
    ry = float((ys * inv).sum() / total)
    # Blend conservatively with MediaPipe iris center to prevent wild jumps
    return 0.65 * cx_px + 0.35 * rx, 0.65 * cy_px + 0.35 * ry


def extract_face_observation(
    landmarks: Any,
    blendshapes: Any | None,
    frame_bgr: np.ndarray,
    refine_pupil: bool = True,
) -> FaceObservation | None:
    """Compute a 50-dim geometric + iris + head-pose feature vector from 478 landmarks."""
    if landmarks is None or len(landmarks) < 478:
        return None

    fh, fw = frame_bgr.shape[:2]
    l_out = _pt(landmarks, LEFT_EYE_OUTER)
    l_in = _pt(landmarks, LEFT_EYE_INNER)
    l_top = _pt(landmarks, LEFT_EYE_TOP)
    l_bot = _pt(landmarks, LEFT_EYE_BOTTOM)
    l_iris = np.mean([_pt(landmarks, i) for i in LEFT_IRIS], axis=0)

    r_in = _pt(landmarks, RIGHT_EYE_INNER)
    r_out = _pt(landmarks, RIGHT_EYE_OUTER)
    r_top = _pt(landmarks, RIGHT_EYE_TOP)
    r_bot = _pt(landmarks, RIGHT_EYE_BOTTOM)
    r_iris = np.mean([_pt(landmarks, i) for i in RIGHT_IRIS], axis=0)

    l_width = max(float(np.linalg.norm(l_in[:2] - l_out[:2])), 1e-5)
    l_height = max(float(np.linalg.norm(l_top[:2] - l_bot[:2])), 1e-5)
    r_width = max(float(np.linalg.norm(r_out[:2] - r_in[:2])), 1e-5)
    r_height = max(float(np.linalg.norm(r_top[:2] - r_bot[:2])), 1e-5)

    gray = None
    if refine_pupil:
        gray = frame_bgr[:, :, 1]  # green channel approximates luma cheaply
        lx, ly = _refine_pupil_darkest(gray, l_iris[0] * fw, l_iris[1] * fh, int(l_width * fw * 0.22))
        rx, ry = _refine_pupil_darkest(gray, r_iris[0] * fw, r_iris[1] * fh, int(r_width * fw * 0.22))
        l_iris[0], l_iris[1] = lx / fw, ly / fh
        r_iris[0], r_iris[1] = rx / fw, ry / fh

    # Eye-local normalized iris coordinates
    l_center = 0.5 * (l_out + l_in)
    r_center = 0.5 * (r_in + r_out)
    l_rel_x = (l_iris[0] - l_center[0]) / l_width
    l_rel_y = (l_iris[1] - 0.5 * (l_top[1] + l_bot[1])) / max(l_height, l_width * 0.25)
    r_rel_x = (r_iris[0] - r_center[0]) / r_width
    r_rel_y = (r_iris[1] - 0.5 * (r_top[1] + r_bot[1])) / max(r_height, r_width * 0.25)

    # Head pose proxies
    nose = _pt(landmarks, NOSE_TIP)
    chin = _pt(landmarks, CHIN)
    forehead = _pt(landmarks, FOREHEAD)
    l_cheek = _pt(landmarks, LEFT_CHEEK)
    r_cheek = _pt(landmarks, RIGHT_CHEEK)

    eye_mid = 0.5 * (l_center + r_center)
    iod = max(float(np.linalg.norm((r_center[:2] - l_center[:2]) * np.array([fw, fh]))), 1.0)
    # Approximate head distance metric (scales inversely with inter-ocular distance)
    head_distance = float(4500.0 / iod)

    face_w = max(float(np.linalg.norm(r_cheek[:2] - l_cheek[:2])), 1e-5)
    face_h = max(float(np.linalg.norm(chin[:2] - forehead[:2])), 1e-5)
    yaw = float((nose[0] - 0.5 * (l_cheek[0] + r_cheek[0])) / face_w)
    pitch = float((nose[1] - 0.5 * (forehead[1] + chin[1])) / face_h)
    roll = float(np.arctan2(r_center[1] - l_center[1], r_center[0] - l_center[0]))

    pose = np.array([yaw, pitch, roll, eye_mid[0], eye_mid[1]], dtype=np.float64)

    # Eye outline shape descriptors (16 left + 16 right relative heights/widths condensed)
    l_contour_pts = np.array([_pt(landmarks, i)[:2] for i in LEFT_EYE_CONTOUR])
    r_contour_pts = np.array([_pt(landmarks, i)[:2] for i in RIGHT_EYE_CONTOUR])
    l_contour_rel = ((l_contour_pts - l_center[:2]) / l_width).reshape(-1)
    r_contour_rel = ((r_contour_pts - r_center[:2]) / r_width).reshape(-1)

    # Subsample contour cleanly to yield a fixed 50-dim vector matching saved samples.npz
    base_feats = np.array(
        [
            l_rel_x,
            l_rel_y,
            r_rel_x,
            r_rel_y,
            0.5 * (l_rel_x + r_rel_x),
            0.5 * (l_rel_y + r_rel_y),
            l_rel_x - r_rel_x,
            l_rel_y - r_rel_y,
            l_height / l_width,
            r_height / r_width,
            yaw,
            pitch,
            roll,
            eye_mid[0],
            eye_mid[1],
            eye_mid[2],
            iod / fw,
            1.0 / max(iod / fw, 1e-4),
            l_iris[0],
            l_iris[1],
            r_iris[0],
            r_iris[1],
        ],
        dtype=np.float64,
    )
    # Take 14 contour features from each eye -> 22 + 14 + 14 = 50 features
    contour_sample = np.concatenate([l_contour_rel[::2][:14], r_contour_rel[::2][:14]])
    features = np.concatenate([base_feats, contour_sample]).astype(np.float64)

    # Blink scores from MediaPipe blendshapes (fallback to EAR ratio if absent)
    left_blink = 0.0
    right_blink = 0.0
    if blendshapes:
        for b in blendshapes:
            if b.category_name == "eyeBlinkLeft":
                left_blink = float(b.score)
            elif b.category_name == "eyeBlinkRight":
                right_blink = float(b.score)
    else:
        left_blink = float(np.clip(1.0 - (l_height / l_width) * 3.5, 0.0, 1.0))
        right_blink = float(np.clip(1.0 - (r_height / r_width) * 3.5, 0.0, 1.0))

    # Face bounding box & lighting / glare diagnostics
    xs = [lm.x * fw for lm in (l_cheek, r_cheek, forehead, chin)]
    ys = [lm.y * fh for lm in (l_cheek, r_cheek, forehead, chin)]
    pad_x = int(0.15 * (max(xs) - min(xs)))
    pad_y = int(0.15 * (max(ys) - min(ys)))
    x1 = max(0, int(min(xs)) - pad_x)
    y1 = max(0, int(min(ys)) - pad_y)
    x2 = min(fw, int(max(xs)) + pad_x)
    y2 = min(fh, int(max(ys)) + pad_y)

    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size > 0:
        light_level = float(roi.mean() / 255.0)
        glare_score = float((roi > 245).mean())
    else:
        light_level = 0.5
        glare_score = 0.0

    return FaceObservation(
        features=features,
        pose=pose,
        head_distance=head_distance,
        left_blink=left_blink,
        right_blink=right_blink,
        light_level=light_level,
        glare_score=glare_score,
        face_bbox=(x1, y1, x2, y2),
    )


class FaceLandmarkDetector:
    """Thin wrapper around mediapipe.tasks.vision.FaceLandmarker."""

    def __init__(self, model_path: Path):
        self.model_path = model_path
        self._landmarker: Any = None
        self._mp: Any = None

    def start(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"FaceLandmarker model not found at {self.model_path}. Run 'bash setup.sh' first."
            )
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, refine_pupil: bool = True) -> FaceObservation | None:
        if self._landmarker is None:
            self.start()
        rgb = frame_bgr[:, :, ::-1].copy()
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_image)
        if not res.face_landmarks:
            return None
        blendshapes = res.face_blendshapes[0] if res.face_blendshapes else None
        return extract_face_observation(
            res.face_landmarks[0],
            blendshapes,
            frame_bgr,
            refine_pupil=refine_pupil,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
