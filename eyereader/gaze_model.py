"""Gaze calibration regression model (Ridge + polynomial basis + posture CV + drift offset)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import MODEL_PATH, SAMPLES_PATH, ensure_data_dirs
from .features import FEATURE_VERSION

log = logging.getLogger("eyereader.gaze_model")


def _expand_poly(z: np.ndarray, degree: int) -> np.ndarray:
    """Build design matrix [1, z] (degree 1) or [1, z, z^2, key cross-terms] (degree 2)."""
    n = z.shape[0]
    cols = [np.ones((n, 1), dtype=np.float64), z]
    if degree >= 2:
        cols.append(z * z)
        # Key iris x head-pose interaction terms (first 6 iris dims x pose dims 10..13)
        if z.shape[1] >= 15:
            iris = z[:, :6]
            pose = z[:, 10:14]
            cross = (iris[:, :, None] * pose[:, None, :]).reshape(n, -1)
            cols.append(cross)
    return np.hstack(cols)


def _fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form Ridge regression solving (X^T X + alpha * I) W = X^T Y (unpenalized intercept)."""
    d = X.shape[1]
    reg = np.eye(d, dtype=np.float64) * alpha
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ Y)


@dataclass
class AccuracyReport:
    mean_error_pt: float
    median_error_pt: float
    p90_error_pt: float
    offset_xy: tuple[float, float]
    per_point_errors: list[float]

    @property
    def mean_error_cm(self) -> float:
        # ~50 pt/cm on a typical 1440x900 Retina logical coordinate space
        return self.mean_error_pt / 50.0

    @property
    def mean_error_deg(self) -> float:
        # Approximate visual angle at 60 cm viewing distance
        return float(np.degrees(np.arctan(self.mean_error_cm / 60.0)))

    @property
    def rating(self) -> str:
        if self.mean_error_pt <= 55:
            return "excellent: about word level"
        if self.mean_error_pt <= 95:
            return "great: line level"
        if self.mean_error_pt <= 160:
            return "usable for paragraphs"
        return "poor: recalibrate"

    def summary(self) -> str:
        pts = ", ".join(f"{e:.0f}" for e in self.per_point_errors)
        return (
            f"mean error {self.mean_error_pt:.0f} pt ≈ {self.mean_error_cm:.1f} cm "
            f"≈ {self.mean_error_deg:.1f}° at 60 cm · {self.rating}\n"
            f"systematic offset x={self.offset_xy[0]:+.0f} y={self.offset_xy[1]:+.0f} pt"
            + (f" · per point: {pts}" if pts else "")
        )


@dataclass
class GazeModel:
    """Maps eye/face feature vectors to logical macOS screen coordinates (x, y)."""

    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    coef: np.ndarray | None = None
    alpha: float = 1.0
    degree: int = 2
    screen: tuple[int, int] = (1440, 900)
    feature_version: int = FEATURE_VERSION
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    learned_offset: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    camera_name: str = ""
    cv_error_px: float = 0.0
    dropped_outliers: int = 0
    calibrated_dist_range: tuple[float, float] = (0.0, 0.0)

    @property
    def is_fitted(self) -> bool:
        return self.coef is not None and self.mean is not None and self.std is not None

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        screen: tuple[int, int],
        auto_select: bool = True,
        alpha: float = 1.0,
        degree: int = 2,
        camera_name: str = "",
        trim_outliers: bool = True,
        head_distances: np.ndarray | None = None,
    ) -> float:
        """Fit standardized Ridge regression with k-fold CV and MAD outlier trimming."""
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        if X.ndim != 2 or Y.ndim != 2 or X.shape[0] < 10:
            raise ValueError(f"Need at least 10 calibration samples, got {X.shape[0]}")

        self.screen = (int(screen[0]), int(screen[1]))
        self.camera_name = camera_name
        if head_distances is not None and len(head_distances) > 0:
            hd = np.asarray(head_distances, dtype=np.float64)
            self.calibrated_dist_range = (float(np.percentile(hd, 5)), float(np.percentile(hd, 95)))

        self.mean = X.mean(axis=0)
        self.std = np.where(X.std(axis=0) < 1e-6, 1.0, X.std(axis=0))
        Z = (X - self.mean) / self.std

        candidates = (
            [(d, a) for d in (1, 2) for a in (0.1, 1.0, 10.0, 100.0)]
            if auto_select
            else [(degree, alpha)]
        )

        best_err = float("inf")
        best_cfg = (degree, alpha)
        k = min(5, max(2, X.shape[0] // 10))
        idx = np.arange(X.shape[0])
        folds = np.array_split(idx, k)

        for deg, a in candidates:
            Phi = _expand_poly(Z, deg)
            errs = []
            for fold_i in range(k):
                val_idx = folds[fold_i]
                tr_idx = np.concatenate([folds[j] for j in range(k) if j != fold_i])
                w = _fit_ridge(Phi[tr_idx], Y[tr_idx], a)
                pred = Phi[val_idx] @ w
                errs.append(np.linalg.norm(pred - Y[val_idx], axis=1))
            mean_err = float(np.concatenate(errs).mean())
            if mean_err < best_err:
                best_err = mean_err
                best_cfg = (deg, a)

        self.degree, self.alpha = best_cfg
        self.cv_error_px = best_err
        Phi_full = _expand_poly(Z, self.degree)
        w_init = _fit_ridge(Phi_full, Y, self.alpha)

        # Robust MAD outlier trimming (drops blink/distraction/saccade spikes)
        self.dropped_outliers = 0
        if trim_outliers and X.shape[0] >= 25:
            residuals = np.linalg.norm(Phi_full @ w_init - Y, axis=1)
            med = float(np.median(residuals))
            mad = float(np.median(np.abs(residuals - med))) + 1e-6
            keep = residuals <= (med + 3.5 * 1.4826 * mad)
            if int(keep.sum()) >= max(15, int(0.8 * X.shape[0])) and not keep.all():
                self.dropped_outliers = int((~keep).sum())
                log.info("dropped %d inconsistent calibration outlier samples", self.dropped_outliers)
                w_init = _fit_ridge(Phi_full[keep], Y[keep], self.alpha)

        self.coef = w_init
        self.offset = np.zeros(2, dtype=np.float64)
        self.learned_offset = np.zeros(2, dtype=np.float64)
        log.info(
            "model selection: alpha=%s degree=%s, cross-validated error %.0f px",
            self.alpha,
            self.degree,
            self.cv_error_px,
        )
        return self.cv_error_px

    def predict(self, feat: np.ndarray, clamp: bool = True) -> tuple[float, float]:
        if not self.is_fitted:
            raise RuntimeError("GazeModel is not calibrated yet.")
        assert self.mean is not None and self.std is not None and self.coef is not None
        x = np.asarray(feat, dtype=np.float64).reshape(1, -1)
        z = (x - self.mean) / self.std
        phi = _expand_poly(z, self.degree)
        pred = (phi @ self.coef)[0] + self.offset + self.learned_offset
        px, py = float(pred[0]), float(pred[1])
        if clamp:
            px = float(np.clip(px, 0.0, self.screen[0]))
            py = float(np.clip(py, 0.0, self.screen[1]))
        return px, py

    def evaluate(self, X: np.ndarray, Y: np.ndarray) -> AccuracyReport:
        preds = np.array([self.predict(row, clamp=False) for row in X], dtype=np.float64)
        diffs = preds - Y
        dists = np.linalg.norm(diffs, axis=1)
        offset_xy = (float(np.median(diffs[:, 0])), float(np.median(diffs[:, 1])))
        return AccuracyReport(
            mean_error_pt=float(dists.mean()),
            median_error_pt=float(np.median(dists)),
            p90_error_pt=float(np.percentile(dists, 90)),
            offset_xy=offset_xy,
            per_point_errors=[float(d) for d in dists],
        )

    def apply_drift_nudge(self, dx: float, dy: float, rate: float = 0.08, max_px: float = 120.0) -> None:
        """Gently nudge learned offset toward confirmed reading targets (online drift correction)."""
        self.learned_offset[0] = float(np.clip(self.learned_offset[0] + dx * rate, -max_px, max_px))
        self.learned_offset[1] = float(np.clip(self.learned_offset[1] + dy * rate, -max_px, max_px))

    def save(self, path: Path | None = None) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted GazeModel.")
        ensure_data_dirs()
        out = path or MODEL_PATH
        np.savez(
            out,
            mean=self.mean,
            std=self.std,
            coef=self.coef,
            alpha=np.array(self.alpha, dtype=np.float64),
            degree=np.array(self.degree, dtype=np.int64),
            screen=np.array(self.screen, dtype=np.int64),
            feature_version=np.array(self.feature_version, dtype=np.int64),
            offset=self.offset,
            learned_offset=self.learned_offset,
            camera=np.array(self.camera_name),
            cv_error_px=np.array(self.cv_error_px, dtype=np.float64),
        )

    @classmethod
    def load(cls, path: Path | None = None) -> GazeModel:
        src = path or MODEL_PATH
        if not src.exists():
            raise FileNotFoundError(f"No saved gaze model at {src}. Run './run.sh calibrate' first.")
        d = np.load(src, allow_pickle=False)
        model = cls(
            mean=d["mean"].astype(np.float64),
            std=d["std"].astype(np.float64),
            coef=d["coef"].astype(np.float64),
            alpha=float(d["alpha"]),
            degree=int(d["degree"]),
            screen=(int(d["screen"][0]), int(d["screen"][1])),
            feature_version=int(d["feature_version"]) if "feature_version" in d else 0,
            offset=d["offset"].astype(np.float64) if "offset" in d else np.zeros(2, dtype=np.float64),
            learned_offset=(
                d["learned_offset"].astype(np.float64) if "learned_offset" in d else np.zeros(2, dtype=np.float64)
            ),
            camera_name=str(d["camera"]) if "camera" in d else "",
            cv_error_px=float(d["cv_error_px"]) if "cv_error_px" in d else 0.0,
        )
        return model


def save_samples(X: np.ndarray, Y: np.ndarray, kind: np.ndarray, path: Path | None = None) -> None:
    ensure_data_dirs()
    np.savez(
        path or SAMPLES_PATH,
        x=np.asarray(X, dtype=np.float64),
        y=np.asarray(Y, dtype=np.float64),
        kind=np.asarray(kind, dtype=np.int64),
        feature_version=np.array(FEATURE_VERSION, dtype=np.int64),
    )
