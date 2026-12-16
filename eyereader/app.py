"""Main Eye Reader application loop and CLI subcommands."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

from . import __app_name__, __version__
from .calibration import run_accuracy_check, run_calibration, run_quickfix
from .config import (
    DATA_DIR,
    LOG_PATH,
    MODEL_PATH,
    VOICES_DIR,
    ensure_data_dirs,
    load_config,
)
from .gaze_model import GazeModel
from .overlay import OverlayWindow
from .reading import ReadingEngine
from .speech import SpeechEngine, download_kokoro_voice
from .text_source import (
    TextLine,
    capture_screen_ocr,
    get_mouse_position,
    query_accessibility_at,
)
from .tracker import GazeTracker

log = logging.getLogger("eyereader.app")


def configure_logging(verbose: bool = False) -> None:
    ensure_data_dirs()
    root = logging.getLogger("eyereader")
    root.setLevel(logging.DEBUG)
    root.handlers.clear()

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    root.addHandler(sh)


def cmd_selftest(cfg: dict[str, Any]) -> int:
    """Verify dependencies, model files, permissions, and core pipeline without blocking."""
    print(f"=== {__app_name__} v{__version__} Self-Test ===")
    ok_all = True

    for mod in ("numpy", "scipy", "cv2", "mediapipe", "onnxruntime", "Quartz", "Vision", "AppKit"):
        try:
            __import__(mod)
            print(f"  [ok]   python module: {mod}")
        except Exception as exc:
            print(f"  [warn] python module: {mod} ({exc})")
            if mod in ("numpy", "cv2"):
                ok_all = False

    for fname in (
        "face_landmarker.task",
        "hand_landmarker.task",
        "eth_xgaze_resnet18_v2.onnx",
        "mobileone_s0_gaze.onnx",
        "gaze_model.npz",
    ):
        p = DATA_DIR / fname
        status = f"present ({p.stat().st_size / 1e6:.1f} MB)" if p.exists() else "missing"
        print(f"  [info] {fname}: {status}")

    kokoro_ok = (VOICES_DIR / "kokoro-v1.0.onnx").exists() and (VOICES_DIR / "voices-v1.0.bin").exists()
    print(f"  [info] kokoro voice files: {'present' if kokoro_ok else 'missing (run ./run.sh setup-voice)'}")

    # Synthetic model fit/predict sanity check
    import numpy as np

    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 50))
    W = rng.normal(size=(50, 2)) * 100.0
    Y = X @ W + np.array([720.0, 450.0])
    m = GazeModel()
    cv_err = m.fit(X, Y, screen=(1440, 900), auto_select=True)
    px, py = m.predict(X[0])
    print(f"  [ok]   GazeModel fit/predict (cv_err={cv_err:.2f} px, sample=({px:.0f}, {py:.0f}))")

    print("Self-test finished:", "PASS" if ok_all else "WARNINGS")
    return 0 if ok_all else 1


def cmd_say_test(cfg: dict[str, Any]) -> int:
    scfg = cfg["speech"]
    speech = SpeechEngine(
        engine=scfg["engine"],
        kokoro_voice=scfg["kokoro_voice"],
        speed=scfg["speed"],
        rate_wpm=scfg["rate_wpm"],
        mac_voice=scfg["voice"],
    )
    backend = speech.start()
    print(f"Speaking test sentence using backend: {backend}")
    speech.speak("Eye Reader speech test. Blink three times quickly to start or stop reading.", interrupt=True)
    time.sleep(4.5)
    speech.stop()
    return 0


def cmd_ocr_test(cfg: dict[str, Any]) -> int:
    ocfg = cfg["ocr"]
    lines = capture_screen_ocr(fast=ocfg["fast"], min_confidence=ocfg["min_confidence"])
    print(f"Apple Vision OCR detected {len(lines)} text lines:")
    for ln in lines[:15]:
        print(f"  ({ln.rect.x:.0f},{ln.rect.y:.0f} {ln.rect.w:.0f}x{ln.rect.h:.0f}) {ln.text[:80]}")
    return 0


def cmd_setup_voice() -> int:
    model_p, voices_p = download_kokoro_voice()
    print(f"Kokoro voice ready:\n  {model_p}\n  {voices_p}")
    return 0


def cmd_report() -> int:
    print(f"Data directory: {DATA_DIR}")
    if MODEL_PATH.exists():
        try:
            m = GazeModel.load()
            print(
                f"Saved model: degree={m.degree}, alpha={m.alpha}, screen={m.screen}, "
                f"camera={m.camera_name or 'unknown'}, offset=({m.offset[0]:+.0f}, {m.offset[1]:+.0f})"
            )
        except Exception as exc:
            print(f"Saved model exists but could not be loaded: {exc}")
    else:
        print("No saved model yet. Run './run.sh calibrate'.")
    if LOG_PATH.exists():
        print(f"Log file: {LOG_PATH} ({LOG_PATH.stat().st_size / 1024:.1f} KB)")
    return 0


def run_live(
    cfg: dict[str, Any],
    mouse_mode: bool = False,
    show_dot: bool = False,
    debug_mode: bool = False,
) -> int:
    """Run the main live eye-tracking + highlight + TTS loop."""
    log.info("%s v%s  (running from %s)", __app_name__, __version__, Path.cwd())

    scfg = cfg["speech"]
    speech = SpeechEngine(
        engine=scfg["engine"],
        kokoro_voice=scfg["kokoro_voice"],
        speed=scfg["speed"],
        rate_wpm=scfg["rate_wpm"],
        mac_voice=scfg["voice"],
    )
    speech.start()

    ocfg = cfg["overlay"]
    overlay = OverlayWindow(
        show_gaze_dot=show_dot or ocfg.get("show_gaze_dot", False),
        padding_px=ocfg["padding_px"],
        corner_radius=ocfg["corner_radius"],
        show_caption=ocfg["caption"],
    )
    overlay.start()

    tcfg = cfg["target"]
    reader = ReadingEngine(
        read_mode=tcfg["read_mode"],
        max_snap_px=tcfg["max_snap_px"],
        dwell_ms=tcfg["dwell_ms"],
        reread_cooldown_s=tcfg["reread_cooldown_s"],
        stick_margin_px=tcfg["stick_margin_px"],
    )

    tracker: GazeTracker | None = None
    model: GazeModel | None = None
    reading_on = mouse_mode  # Start ON immediately in --mouse mode; blink-toggle in gaze mode

    if not mouse_mode:
        model = GazeModel.load()
        tracker = GazeTracker(cfg, model=model)
        tracker.start(enable_hand=cfg["scroll"].get("hand", True))
        log.info("ready — blink 3 times quickly (or close eyes ~1 s) to toggle reading ON/OFF. Ctrl+C to quit.")
    else:
        log.info("running in --mouse mode (move cursor over text to highlight & read). Ctrl+C to quit.")

    ocr_interval = float(cfg["ocr"]["interval_s"])
    last_ocr_t = 0.0
    cached_lines: list[TextLine] = []

    try:
        while True:
            now = time.monotonic()
            if mouse_mode:
                gx, gy = get_mouse_position()
                is_fix = True
            else:
                assert tracker is not None
                gf = tracker.step()
                if gf is None:
                    overlay.pump_events()
                    time.sleep(0.01)
                    continue
                gx, gy, is_fix = gf.x, gf.y, gf.is_fixation
                if gf.blink_event is not None and gf.blink_event.kind.startswith("toggle_"):
                    reading_on = not reading_on
                    speech.beep("Tink" if reading_on else "Pop")
                    if not reading_on:
                        speech.cancel()
                        overlay.clear_highlight()
                    log.info("reading %s (%s)", "ON" if reading_on else "OFF", gf.blink_event.kind)

            overlay.update(gaze_xy=(gx, gy), reading_on=reading_on)

            if not reading_on or not is_fix:
                time.sleep(0.015)
                continue

            # Query macOS Accessibility first (fast, exact text), fallback to periodic Vision OCR
            lines: list[TextLine] = []
            if tcfg.get("use_accessibility", True):
                ax_line = query_accessibility_at(gx, gy)
                if ax_line is not None:
                    lines = [ax_line]

            if not lines:
                if now - last_ocr_t >= ocr_interval:
                    cached_lines = capture_screen_ocr(
                        fast=cfg["ocr"]["fast"],
                        min_confidence=cfg["ocr"]["min_confidence"],
                        roi_center=(gx, gy),
                    )
                    last_ocr_t = now
                lines = cached_lines

            target = reader.update(gx, gy, lines, now)
            if target is not None:
                highlight_rect = target.word.rect if ocfg.get("focus") == "word" else target.line.rect
                overlay.update(highlight=highlight_rect, caption=target.speak_text[:80])
                log.info("reading from %r: %s", target.word.text, target.speak_text[:80])

                def _on_word(idx: int, words=target.speak_words, line_rect=target.line.rect) -> None:
                    if ocfg.get("focus") == "word" and 0 <= idx < len(words):
                        overlay.update(highlight=words[idx].rect)
                    else:
                        overlay.update(highlight=line_rect)

                speech.speak(
                    target.speak_text,
                    interrupt=True,
                    words=[w.text for w in target.speak_words],
                    on_word=_on_word,
                )

                # Online drift correction: gently pull offset toward snapped word center
                if model is not None and cfg["gaze"].get("drift_correction", True):
                    model.apply_drift_nudge(target.word.rect.cx - gx, target.word.rect.cy - gy)

            if debug_mode:
                log.debug("pos=(%.0f, %.0f) reading=%s lines=%d", gx, gy, reading_on, len(lines))

            time.sleep(0.015)
    except KeyboardInterrupt:
        log.info("shutting down...")
    finally:
        overlay.close()
        speech.stop()
        if tracker is not None:
            tracker.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="eyereader",
        description="TTS Highlight Eye Tracker (Mac) — webcam gaze tracking, screen text highlighting, and neural TTS.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=("run", "calibrate", "quickfix", "accuracy", "selftest", "say-test", "ocr-test", "debug", "setup-voice", "report"),
        help="Subcommand to run (default: run)",
    )
    parser.add_argument("--dot", action="store_true", help="Show live red gaze dot on screen")
    parser.add_argument("--mouse", action="store_true", help="Use mouse cursor instead of webcam gaze")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose debug logging")

    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose or args.command == "debug")
    cfg = load_config()

    if args.command == "selftest":
        return cmd_selftest(cfg)
    if args.command == "say-test":
        return cmd_say_test(cfg)
    if args.command == "ocr-test":
        return cmd_ocr_test(cfg)
    if args.command == "setup-voice":
        return cmd_setup_voice()
    if args.command == "report":
        return cmd_report()
    if args.command == "calibrate":
        _, report = run_calibration(cfg)
        print("\nCalibration summary:\n" + report.summary())
        return 0
    if args.command == "accuracy":
        report = run_accuracy_check(cfg)
        print("\nAccuracy check:\n" + report.summary())
        return 0
    if args.command == "quickfix":
        report = run_quickfix(cfg)
        print("\nQuickfix complete:\n" + report.summary())
        return 0

    return run_live(
        cfg,
        mouse_mode=args.mouse,
        show_dot=args.dot or args.command == "debug",
        debug_mode=args.command == "debug",
    )
