"""Interactive calibration (5x5 grid + smooth pursuit + 9-pt validation) and accuracy check."""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from .config import CHECKS_DIR, ensure_data_dirs
from .gaze_model import AccuracyReport, GazeModel, save_samples
from .text_source import get_screen_size
from .tracker import GazeTracker

log = logging.getLogger("eyereader.calibration")


def _grid_points(grid: int, margin: float, sw: int, sh: int) -> list[tuple[float, float]]:
    xs = np.linspace(sw * margin, sw * (1.0 - margin), grid)
    ys = np.linspace(sh * margin, sh * (1.0 - margin), grid)
    pts: list[tuple[float, float]] = []
    for row_i, y in enumerate(ys):
        row_xs = xs if row_i % 2 == 0 else xs[::-1]
        for x in row_xs:
            pts.append((float(x), float(y)))
    return pts


def _draw_dot_canvas(
    sw: int,
    sh: int,
    dot_xy: tuple[float, float],
    progress: float,
    title: str,
    subtitle: str = "",
) -> np.ndarray:
    canvas = np.full((sh, sw, 3), 24, dtype=np.uint8)
    cx, cy = int(round(dot_xy[0])), int(round(dot_xy[1]))
    # Outer ring + inner fixation dot
    cv2.circle(canvas, (cx, cy), 22, (70, 70, 80), 2, cv2.LINE_AA)
    if progress > 0:
        cv2.ellipse(
            canvas,
            (cx, cy),
            (22, 22),
            -90,
            0,
            int(360 * min(1.0, progress)),
            (80, 210, 120),
            3,
            cv2.LINE_AA,
        )
    cv2.circle(canvas, (cx, cy), 6, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, title, (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (220, 220, 225), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (40, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 170), 1, cv2.LINE_AA)
    return canvas


def run_calibration(cfg: dict[str, Any]) -> tuple[GazeModel, AccuracyReport]:
    """Run fullscreen grid + smooth pursuit calibration, fit GazeModel, and validate."""
    sw, sh = get_screen_size()
    ccfg = cfg["calibration"]
    tracker = GazeTracker(cfg, model=None)
    tracker.start(enable_hand=False)

    win_name = "Eye Reader Calibration"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    X_list: list[np.ndarray] = []
    Y_list: list[tuple[float, float]] = []
    kind_list: list[int] = []

    try:
        # Phase 1: Static grid points (default 5x5 = 25 dots)
        pts = _grid_points(ccfg["grid"], ccfg["margin"], sw, sh)
        settle_s = ccfg["settle_ms"] / 1000.0
        collect_s = ccfg["collect_ms"] / 1000.0

        for idx, (tx, ty) in enumerate(pts, start=1):
            t_start = time.monotonic()
            while True:
                elapsed = time.monotonic() - t_start
                if elapsed >= settle_s + collect_s:
                    break
                prog = max(0.0, (elapsed - settle_s) / max(collect_s, 0.01))
                frame = _draw_dot_canvas(
                    sw,
                    sh,
                    (tx, ty),
                    prog,
                    f"Calibration {idx}/{len(pts)} — follow the white dot",
                    "Press ESC to cancel",
                )
                cv2.imshow(win_name, frame)
                if (cv2.waitKey(10) & 0xFF) == 27:
                    raise KeyboardInterrupt("Calibration cancelled by user")

                if elapsed >= settle_s:
                    gf = tracker.step()
                    if gf is not None and not tracker.blink.is_closed:
                        X_list.append(gf.feature_vec)
                        Y_list.append((tx, ty))
                        kind_list.append(0)

        # Phase 2: Smooth pursuit Lissajous path
        pursuit_s = float(ccfg.get("pursuit_s", 15.0))
        if pursuit_s > 0:
            t0 = time.monotonic()
            mx, my = sw * ccfg["margin"], sh * ccfg["margin"]
            ax, ay = 0.5 * (sw - 2 * mx), 0.5 * (sh - 2 * my)
            while True:
                elapsed = time.monotonic() - t0
                if elapsed >= pursuit_s:
                    break
                phase = elapsed / pursuit_s * 2.0 * math.pi
                tx = sw * 0.5 + ax * math.sin(2.0 * phase)
                ty = sh * 0.5 + ay * math.sin(3.0 * phase)
                frame = _draw_dot_canvas(
                    sw,
                    sh,
                    (tx, ty),
                    elapsed / pursuit_s,
                    "Smooth pursuit — keep following the moving dot",
                    "Press ESC to cancel",
                )
                cv2.imshow(win_name, frame)
                if (cv2.waitKey(10) & 0xFF) == 27:
                    raise KeyboardInterrupt("Calibration cancelled by user")

                gf = tracker.step()
                if gf is not None and not tracker.blink.is_closed:
                    X_list.append(gf.feature_vec)
                    Y_list.append((tx, ty))
                    kind_list.append(1)

        if len(X_list) < 20:
            raise RuntimeError(f"Too few face samples captured ({len(X_list)}). Check lighting & camera.")

        X = np.vstack(X_list)
        Y = np.array(Y_list, dtype=np.float64)
        kind = np.array(kind_list, dtype=np.int64)
        save_samples(X, Y, kind)

        model = GazeModel()
        model.fit(
            X,
            Y,
            screen=(sw, sh),
            auto_select=cfg["gaze"].get("auto_select", True),
            alpha=cfg["gaze"]["ridge_alpha"],
            degree=cfg["gaze"]["poly_degree"],
            camera_name=tracker.camera.camera_name,
        )

        # Phase 3: 9-point validation
        val_pts = _grid_points(3, 0.14, sw, sh)
        val_X: list[np.ndarray] = []
        val_Y: list[tuple[float, float]] = []
        for idx, (tx, ty) in enumerate(val_pts, start=1):
            t_start = time.monotonic()
            pt_feats: list[np.ndarray] = []
            while True:
                elapsed = time.monotonic() - t_start
                if elapsed >= settle_s + 0.65:
                    break
                prog = max(0.0, (elapsed - settle_s) / 0.65)
                frame = _draw_dot_canvas(
                    sw,
                    sh,
                    (tx, ty),
                    prog,
                    f"Validation {idx}/{len(val_pts)} — look at the dot",
                    "Measuring accuracy...",
                )
                cv2.imshow(win_name, frame)
                if (cv2.waitKey(10) & 0xFF) == 27:
                    break
                if elapsed >= settle_s:
                    gf = tracker.step()
                    if gf is not None and not tracker.blink.is_closed:
                        pt_feats.append(gf.feature_vec)
            if pt_feats:
                val_X.append(np.median(np.vstack(pt_feats), axis=0))
                val_Y.append((tx, ty))

        if val_X:
            report = model.evaluate(np.vstack(val_X), np.array(val_Y, dtype=np.float64))
            # Apply gentle systematic offset correction if consistent
            ox, oy = report.offset_xy
            model.offset = np.array([-0.5 * ox, -0.5 * oy], dtype=np.float64)
            ensure_data_dirs()
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            np.savez(
                CHECKS_DIR / f"{stamp}-calibration.npz",
                val_x=np.vstack(val_X),
                val_y=np.array(val_Y, dtype=np.float64),
                mean_error_pt=np.array(report.mean_error_pt),
            )
        else:
            report = AccuracyReport(0.0, 0.0, 0.0, (0.0, 0.0), [])

        model.save()
        log.info("calibration complete (%d samples)\n%s", len(X_list), report.summary())
        return model, report
    finally:
        cv2.destroyAllWindows()
        tracker.stop()


def run_accuracy_check(cfg: dict[str, Any]) -> AccuracyReport:
    """Measure live 9-point accuracy of the currently saved GazeModel."""
    model = GazeModel.load()
    sw, sh = get_screen_size()
    tracker = GazeTracker(cfg, model=model)
    tracker.start(enable_hand=False)

    win_name = "Eye Reader Accuracy Check"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    val_pts = _grid_points(3, 0.14, sw, sh)
    val_X: list[np.ndarray] = []
    val_Y: list[tuple[float, float]] = []
    try:
        for idx, (tx, ty) in enumerate(val_pts, start=1):
            t_start = time.monotonic()
            pt_feats: list[np.ndarray] = []
            while True:
                elapsed = time.monotonic() - t_start
                if elapsed >= 1.2:
                    break
                prog = max(0.0, (elapsed - 0.5) / 0.7)
                frame = _draw_dot_canvas(
                    sw,
                    sh,
                    (tx, ty),
                    prog,
                    f"Accuracy Check {idx}/{len(val_pts)}",
                    "Press ESC to cancel",
                )
                cv2.imshow(win_name, frame)
                if (cv2.waitKey(10) & 0xFF) == 27:
                    raise KeyboardInterrupt("Accuracy check cancelled")
                if elapsed >= 0.5:
                    gf = tracker.step()
                    if gf is not None and not tracker.blink.is_closed:
                        pt_feats.append(gf.feature_vec)
            if pt_feats:
                val_X.append(np.median(np.vstack(pt_feats), axis=0))
                val_Y.append((tx, ty))

        report = model.evaluate(np.vstack(val_X), np.array(val_Y, dtype=np.float64))
        ensure_data_dirs()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        np.savez(
            CHECKS_DIR / f"{stamp}-accuracy.npz",
            val_x=np.vstack(val_X),
            val_y=np.array(val_Y, dtype=np.float64),
            mean_error_pt=np.array(report.mean_error_pt),
        )
        return report
    finally:
        cv2.destroyAllWindows()
        tracker.stop()


def run_quickfix(cfg: dict[str, Any]) -> AccuracyReport:
    """Fast 5-point offset recalibration after shifting chair/posture (~8 seconds)."""
    model = GazeModel.load()
    sw, sh = get_screen_size()
    tracker = GazeTracker(cfg, model=model)
    tracker.start(enable_hand=False)

    win_name = "Eye Reader Quickfix (5 points)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    pts = [
        (sw * 0.50, sh * 0.50),
        (sw * 0.16, sh * 0.18),
        (sw * 0.84, sh * 0.18),
        (sw * 0.84, sh * 0.82),
        (sw * 0.16, sh * 0.82),
    ]
    val_X: list[np.ndarray] = []
    val_Y: list[tuple[float, float]] = []
    try:
        for idx, (tx, ty) in enumerate(pts, start=1):
            t_start = time.monotonic()
            pt_feats: list[np.ndarray] = []
            while True:
                elapsed = time.monotonic() - t_start
                if elapsed >= 1.1:
                    break
                prog = max(0.0, (elapsed - 0.45) / 0.65)
                frame = _draw_dot_canvas(
                    sw,
                    sh,
                    (tx, ty),
                    prog,
                    f"Quickfix {idx}/{len(pts)} — look at the dot",
                    "Fast posture offset correction · Press ESC to cancel",
                )
                cv2.imshow(win_name, frame)
                if (cv2.waitKey(10) & 0xFF) == 27:
                    raise KeyboardInterrupt("Quickfix cancelled")
                if elapsed >= 0.45:
                    gf = tracker.step()
                    if gf is not None and not tracker.blink.is_closed:
                        pt_feats.append(gf.feature_vec)
            if pt_feats:
                val_X.append(np.median(np.vstack(pt_feats), axis=0))
                val_Y.append((tx, ty))

        if not val_X:
            raise RuntimeError("No face samples captured during quickfix.")

        X_arr = np.vstack(val_X)
        Y_arr = np.array(val_Y, dtype=np.float64)
        before = model.evaluate(X_arr, Y_arr)
        ox, oy = before.offset_xy
        model.offset = model.offset + np.array([-ox, -oy], dtype=np.float64)
        model.learned_offset = np.zeros(2, dtype=np.float64)
        after = model.evaluate(X_arr, Y_arr)
        model.save()

        ensure_data_dirs()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        np.savez(
            CHECKS_DIR / f"{stamp}-quickfix.npz",
            val_x=X_arr,
            val_y=Y_arr,
            mean_error_before=np.array(before.mean_error_pt),
            mean_error_after=np.array(after.mean_error_pt),
        )
        log.info("quickfix offset applied (%+.0f, %+.0f): %.0f pt -> %.0f pt", -ox, -oy, before.mean_error_pt, after.mean_error_pt)
        return after
    finally:
        cv2.destroyAllWindows()
        tracker.stop()
