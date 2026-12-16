"""Signal processing filters for gaze smoothing, fixation detection, and blink toggles."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * max(dt, 1e-6)
    return r / (r + 1.0)


class OneEuroFilter1D:
    """Adaptive One-Euro low-pass filter (Casiez et al., CHI 2012)."""

    def __init__(self, min_cutoff: float = 0.5, beta: float = 0.004, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, t: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        dt = max(t - self._t_prev, 1e-4)
        dx = (x - self._x_prev) / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


class OneEuroFilter2D:
    """2D screen-space One-Euro filter with saccade/fixation velocity estimate."""

    def __init__(self, min_cutoff: float = 0.5, beta: float = 0.004, fixation_velocity_px_s: float = 900.0):
        self.fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)
        self.fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)
        self.fixation_velocity_px_s = float(fixation_velocity_px_s)
        self._last_pt: tuple[float, float] | None = None
        self._last_t: float | None = None
        self.velocity_px_s: float = 0.0

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()
        self._last_pt = None
        self._last_t = None
        self.velocity_px_s = 0.0

    def update(self, x: float, y: float, t: float) -> tuple[float, float, bool]:
        """Return (filtered_x, filtered_y, is_fixation)."""
        sx = self.fx(x, t)
        sy = self.fy(y, t)
        if self._last_pt is not None and self._last_t is not None:
            dt = max(t - self._last_t, 1e-4)
            dist = math.hypot(sx - self._last_pt[0], sy - self._last_pt[1])
            self.velocity_px_s = dist / dt
        else:
            self.velocity_px_s = 0.0
        self._last_pt = (sx, sy)
        self._last_t = t
        is_fixation = self.velocity_px_s <= self.fixation_velocity_px_s
        return sx, sy, is_fixation


@dataclass
class BlinkEvent:
    kind: str  # "blink", "toggle_multi_blink", "toggle_long_close"
    duration_ms: float
    timestamp: float


@dataclass
class BlinkDetector:
    """Detect intentional triple-blinks and long eye closures to toggle reading ON/OFF."""

    close_threshold: float = 0.50
    open_threshold: float = 0.32
    require_both_eyes: bool = True
    min_closed_ms: float = 40.0
    max_closed_ms: float = 450.0
    max_gap_ms: float = 600.0
    blinks_required: int = 3
    refractory_ms: float = 1200.0
    long_close_toggle: bool = True
    long_close_min_ms: float = 700.0
    long_close_max_ms: float = 2500.0
    adaptive: bool = True

    _is_closed: bool = field(default=False, init=False)
    _closed_since: float = field(default=0.0, init=False)
    _blink_times: list[float] = field(default_factory=list, init=False)
    _last_toggle_t: float = field(default=-1e9, init=False)
    _last_blink_end_t: float = field(default=-1e9, init=False)
    _open_baseline: float = field(default=0.08, init=False)

    @property
    def is_closed(self) -> bool:
        return self._is_closed

    def in_post_blink_freeze(self, now: float, freeze_ms: float) -> bool:
        return self._is_closed or ((now - self._last_blink_end_t) * 1000.0 < freeze_ms)

    def update(self, left_blink: float, right_blink: float, now: float) -> BlinkEvent | None:
        """Update with MediaPipe eyeBlinkLeft / eyeBlinkRight scores in [0, 1]."""
        if self.require_both_eyes:
            closed_score = min(left_blink, right_blink)
            open_score = max(left_blink, right_blink)
        else:
            closed_score = max(left_blink, right_blink)
            open_score = min(left_blink, right_blink)

        # Adapt thresholds gently to each user's natural open-eye baseline
        eff_close = self.close_threshold
        eff_open = self.open_threshold
        if self.adaptive:
            if not self._is_closed and closed_score < self.close_threshold * 0.75:
                self._open_baseline = 0.98 * self._open_baseline + 0.02 * closed_score
            eff_close = min(0.85, max(self.close_threshold, self._open_baseline + 0.34))
            eff_open = min(eff_close - 0.12, max(self.open_threshold, self._open_baseline + 0.16))

        if not self._is_closed:
            if closed_score >= eff_close:
                self._is_closed = True
                self._closed_since = now
            return None

        # Currently closed; check for reopening
        if open_score <= eff_open:
            self._is_closed = False
            dur_ms = (now - self._closed_since) * 1000.0
            self._last_blink_end_t = now
            in_refractory = (now - self._last_toggle_t) * 1000.0 < self.refractory_ms

            if self.long_close_toggle and self.long_close_min_ms <= dur_ms <= self.long_close_max_ms:
                self._blink_times.clear()
                if not in_refractory:
                    self._last_toggle_t = now
                    return BlinkEvent("toggle_long_close", dur_ms, now)
                return BlinkEvent("blink", dur_ms, now)

            if self.min_closed_ms <= dur_ms <= self.max_closed_ms:
                if self._blink_times and (now - self._blink_times[-1]) * 1000.0 > self.max_gap_ms:
                    self._blink_times.clear()
                self._blink_times.append(now)
                if len(self._blink_times) >= self.blinks_required and not in_refractory:
                    self._blink_times.clear()
                    self._last_toggle_t = now
                    return BlinkEvent("toggle_multi_blink", dur_ms, now)
                return BlinkEvent("blink", dur_ms, now)

        return None
