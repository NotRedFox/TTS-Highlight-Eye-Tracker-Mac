"""Reading target selection, dwell/cooldown state machine, and speech text normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text_source import TextLine, WordBox


def normalize_for_speech(text: str, slash_style: str = "divided") -> str:
    """Clean UI/code/punctuation artifacts so TTS sounds natural."""
    out = text.strip()
    if not out:
        return ""
    if slash_style == "divided":
        out = re.sub(r"(\d)\s*/\s*(\d)", r"\1 divided by \2", out)
    out = out.replace("→", " to ").replace("≈", " approximately ").replace("·", ", ")
    out = re.sub(r"^[•\-\*]+\s*", "", out)
    out = re.sub(r"\s+", " ", out)
    return out.strip()


@dataclass
class ReadingTarget:
    word: WordBox
    line: TextLine
    speak_text: str
    speak_words: list[WordBox] = field(default_factory=list)


@dataclass
class ReadingEngine:
    """Snaps gaze/pointer coordinates to screen words and manages dwell & re-read cooldowns."""

    read_mode: str = "from_word"  # "word", "from_word", "line", "paragraph"
    max_snap_px: float = 120.0
    dwell_ms: float = 450.0
    reread_cooldown_s: float = 8.0
    stick_margin_px: float = 12.0
    line_stick_px: float = 28.0  # 1D reading prior: resist ±28 pt vertical line-jumps while reading

    _candidate_key: str | None = field(default=None, init=False)
    _candidate_since: float = field(default=0.0, init=False)
    _recent_spoken: dict[str, float] = field(default_factory=dict, init=False)
    _current_word: WordBox | None = field(default=None, init=False)
    _current_line_y: float | None = field(default=None, init=False)

    def reset(self) -> None:
        self._candidate_key = None
        self._candidate_since = 0.0
        self._current_word = None
        self._current_line_y = None

    def find_nearest_word(self, px: float, py: float, lines: list[TextLine]) -> tuple[WordBox, TextLine] | None:
        """Return the closest word within max_snap_px with 1D line-tracking prior & word hysteresis."""
        best: tuple[float, WordBox, TextLine] | None = None
        for ln in lines:
            if ln.rect.distance_to_point(px, py) > self.max_snap_px + 20.0:
                continue
            on_active_line = self._current_line_y is not None and abs(ln.rect.cy - self._current_line_y) < 12.0
            for w in ln.words:
                dist = w.rect.distance_to_point(px, py)
                if on_active_line:
                    dist = max(0.0, dist - self.line_stick_px)
                if self._current_word is not None and w.text == self._current_word.text and abs(w.rect.cy - self._current_word.rect.cy) < 10:
                    dist = max(0.0, dist - self.stick_margin_px)
                if dist <= self.max_snap_px:
                    if best is None or dist < best[0]:
                        best = (dist, w, ln)
        if best is None:
            return None
        return best[1], best[2]

    def _build_speak_words(self, word: WordBox, line: TextLine, lines: list[TextLine]) -> list[WordBox]:
        if self.read_mode == "word":
            return [word]
        if self.read_mode == "line":
            return list(line.words)
        if self.read_mode == "from_word":
            rest = list(line.words[word.word_index :])
            return rest or [word]
        # "paragraph": include adjacent lines within ~2.2x line height
        collected: list[WordBox] = list(line.words[word.word_index :])
        prev_y2 = line.rect.y2
        line_h = max(line.rect.h, 14.0)
        seen = False
        for ln in lines:
            if ln is line:
                seen = True
                continue
            if not seen:
                continue
            gap = ln.rect.y - prev_y2
            if 0.0 <= gap <= line_h * 2.2 and abs(ln.rect.x - line.rect.x) < 120.0:
                collected.extend(ln.words)
                prev_y2 = ln.rect.y2
            else:
                break
        return collected or [word]

    def _build_speak_text(self, speak_words: list[WordBox]) -> str:
        return " ".join(w.text for w in speak_words)

    def update(self, px: float, py: float, lines: list[TextLine], now: float) -> ReadingTarget | None:
        """Return a ReadingTarget once the user dwells on a word past dwell_ms and outside cooldown."""
        hit = self.find_nearest_word(px, py, lines)
        if hit is None:
            self._candidate_key = None
            return None

        word, line = hit
        key = f"{round(word.rect.cx / 16)}:{round(word.rect.cy / 16)}:{word.text.lower()}"

        # Prune expired cooldown entries
        self._recent_spoken = {k: t for k, t in self._recent_spoken.items() if now - t < self.reread_cooldown_s}

        if key != self._candidate_key:
            self._candidate_key = key
            self._candidate_since = now
            return None

        if (now - self._candidate_since) * 1000.0 < self.dwell_ms:
            return None

        if key in self._recent_spoken:
            return None

        self._recent_spoken[key] = now
        self._current_word = word
        self._current_line_y = line.rect.cy
        speak_words = self._build_speak_words(word, line, lines)
        speak_text = normalize_for_speech(self._build_speak_text(speak_words))
        if not speak_text:
            return None
        return ReadingTarget(word=word, line=line, speak_text=speak_text, speak_words=speak_words)
