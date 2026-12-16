"""Unit tests for Eye Reader core algorithms (config, filters, gaze model, reading engine)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from eyereader.config import DEFAULT_CONFIG, load_config, save_config
from eyereader.filters import BlinkDetector, OneEuroFilter2D
from eyereader.gaze_model import GazeModel
from eyereader.reading import ReadingEngine, normalize_for_speech
from eyereader.text_source import Rect, TextLine, _split_line_to_words


def test_config_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "config.json"
        cfg = load_config(p)
        assert cfg["calibration"]["grid"] == DEFAULT_CONFIG["calibration"]["grid"]
        cfg["speech"]["speed"] = 1.25
        save_config(cfg, p)
        reloaded = load_config(p)
        assert reloaded["speech"]["speed"] == 1.25
        assert reloaded["blink"]["blinks_required"] == 3


def test_one_euro_filter_smooths_jitter() -> None:
    f = OneEuroFilter2D(min_cutoff=0.5, beta=0.004, fixation_velocity_px_s=900.0)
    rng = np.random.default_rng(0)
    raw = 500.0 + rng.normal(0.0, 12.0, size=60)
    out = []
    for i, val in enumerate(raw):
        sx, _, _ = f.update(float(val), 300.0, i / 30.0)
        out.append(sx)
    assert np.std(out[10:]) < np.std(raw[10:])


def test_blink_detector_triple_blink_and_long_close() -> None:
    det = BlinkDetector(blinks_required=3, min_closed_ms=40, max_closed_ms=450, max_gap_ms=600)
    t = 0.0
    ev = None
    for _ in range(3):
        det.update(0.8, 0.8, t)
        t += 0.12
        ev = det.update(0.1, 0.1, t)
        t += 0.15
    assert ev is not None and ev.kind == "toggle_multi_blink"

    # Past refractory window, test long close toggle
    t += 2.0
    det.update(0.9, 0.9, t)
    t += 1.0
    ev2 = det.update(0.1, 0.1, t)
    assert ev2 is not None and ev2.kind == "toggle_long_close"


def test_gaze_model_fit_predict_and_save_load() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 50))
    true_w = rng.normal(size=(50, 2)) * 40.0
    Y = X @ true_w + np.array([700.0, 450.0])

    model = GazeModel()
    cv_err = model.fit(X, Y, screen=(1440, 900), auto_select=True, camera_name="TestCam")
    assert cv_err < 25.0

    report = model.evaluate(X[:10], Y[:10])
    assert report.mean_error_pt < 25.0

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "gaze_model.npz"
        model.save(p)
        loaded = GazeModel.load(p)
        assert loaded.camera_name == "TestCam"
        assert np.allclose(model.predict(X[0]), loaded.predict(X[0]))


def test_reading_engine_dwell_and_cooldown() -> None:
    rect = Rect(100, 200, 300, 24)
    text = "The quick brown fox jumps"
    words = _split_line_to_words(text, rect, line_index=0)
    line = TextLine(text=text, rect=rect, words=words, source="ocr")

    engine = ReadingEngine(read_mode="from_word", dwell_ms=400, reread_cooldown_s=5.0)
    target_word = words[2]  # "brown"

    # Before dwell elapses -> None
    assert engine.update(target_word.rect.cx, target_word.rect.cy, [line], 1.0) is None
    assert engine.update(target_word.rect.cx, target_word.rect.cy, [line], 1.2) is None

    # After dwell elapses -> triggers reading from "brown"
    hit = engine.update(target_word.rect.cx, target_word.rect.cy, [line], 1.5)
    assert hit is not None
    assert hit.word.text == "brown"
    assert hit.speak_text == "brown fox jumps"

    # Within cooldown -> does not immediately re-trigger
    assert engine.update(target_word.rect.cx, target_word.rect.cy, [line], 2.5) is None


def test_normalize_for_speech() -> None:
    assert normalize_for_speech("• 3/4 → 0.75") == "3 divided by 4 to 0.75"


def test_gaze_model_trims_outliers() -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(size=(100, 50))
    true_w = rng.normal(size=(50, 2)) * 20.0
    Y = X @ true_w + np.array([720.0, 450.0])
    # Inject 4 wild distraction/blink outliers
    Y[:4] += np.array([600.0, -500.0])

    model = GazeModel()
    model.fit(X, Y, screen=(1440, 900), auto_select=False, alpha=1.0, degree=1, trim_outliers=True)
    assert model.dropped_outliers >= 3
    clean_report = model.evaluate(X[10:25], Y[10:25])
    assert clean_report.mean_error_pt < 25.0


def test_word_schedule_sums_to_duration() -> None:
    from eyereader.speech import compute_word_schedule

    sched = compute_word_schedule(["Eye", "Reader", "tracks", "gaze."], 2.0)
    assert len(sched) == 4
    assert abs(sum(sched) - 2.0) < 1e-6
    assert sched[3] > sched[0]


