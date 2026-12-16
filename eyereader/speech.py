"""Speech synthesis engine: Kokoro ONNX neural TTS with automatic macOS `say` fallback
and timed word-by-word highlight callbacks."""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import VOICES_DIR, ensure_data_dirs

log = logging.getLogger("eyereader.speech")

KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"


def compute_word_schedule(words: list[str], total_duration_s: float) -> list[float]:
    """Return per-word display durations (seconds) proportional to spoken length."""
    if not words or total_duration_s <= 0.0:
        return []
    weights = [max(2.0, float(len(w)) + (2.5 if w.endswith((".", "!", "?", ";")) else (1.2 if w.endswith(",") else 0.0))) for w in words]
    total_w = sum(weights)
    return [total_duration_s * (w / total_w) for w in weights]


@dataclass
class _SpeechJob:
    text: str
    words: list[str]
    on_word: Callable[[int], None] | None = None


def download_kokoro_voice() -> tuple[Path, Path]:
    """Download Kokoro v1.0 ONNX weights and voices bundle into ~/.eyereader/voices/."""
    ensure_data_dirs()
    model_path = VOICES_DIR / "kokoro-v1.0.onnx"
    voices_path = VOICES_DIR / "voices-v1.0.bin"
    for url, dst in ((KOKORO_MODEL_URL, model_path), (KOKORO_VOICES_URL, voices_path)):
        if dst.exists():
            log.info("already present: %s", dst)
            continue
        log.info("downloading %s -> %s", url, dst)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
    return model_path, voices_path


class SpeechEngine:
    """Asynchronous TTS worker preferring Kokoro ONNX, gracefully falling back to macOS `say`."""

    def __init__(
        self,
        engine: str = "auto",
        kokoro_voice: str = "af_heart",
        speed: float = 1.0,
        rate_wpm: int = 190,
        mac_voice: str = "",
    ):
        self.requested_engine = engine
        self.kokoro_voice = kokoro_voice
        self.speed = float(speed)
        self.rate_wpm = int(rate_wpm)
        self.mac_voice = mac_voice

        self.active_engine: str = "none"
        self._kokoro: Any = None
        self._sd: Any = None
        self._queue: queue.Queue[_SpeechJob | None] = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._cancel_evt = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        """Initialize TTS backend and start playback worker thread."""
        if self.requested_engine in ("auto", "kokoro"):
            if self._try_init_kokoro():
                self.active_engine = "kokoro"
        if self.active_engine == "none":
            if sys.platform == "darwin" and shutil.which("say"):
                self.active_engine = "macos-say"
            else:
                self.active_engine = "noop"

        log.info("speech engine: %s", self.active_engine)
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name="eyereader-speech", daemon=True)
        self._thread.start()
        return self.active_engine

    def _try_init_kokoro(self) -> bool:
        model_path = VOICES_DIR / "kokoro-v1.0.onnx"
        voices_path = VOICES_DIR / "voices-v1.0.bin"
        if not (model_path.exists() and voices_path.exists()):
            return False
        try:
            import sounddevice as sd
            from kokoro_onnx import Kokoro

            kokoro = Kokoro(str(model_path), str(voices_path))
            # Smoke-test phonemizer (catches missing espeak-ng-data upfront!)
            kokoro.create("ok", voice=self.kokoro_voice, speed=self.speed, lang="en-us")
            self._kokoro = kokoro
            self._sd = sd
            return True
        except Exception as exc:
            log.warning("Kokoro unavailable (%s); falling back to macOS 'say'", exc)
            self._kokoro = None
            return False

    def speak(
        self,
        text: str,
        interrupt: bool = True,
        words: list[str] | None = None,
        on_word: Callable[[int], None] | None = None,
    ) -> None:
        """Queue text to be spoken; optionally interrupts current utterance and emits per-word callbacks."""
        text = text.strip()
        if not text:
            return
        if interrupt:
            self.cancel()
        job = _SpeechJob(text=text, words=words or text.split(), on_word=on_word)
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            pass

    def cancel(self) -> None:
        """Stop currently playing audio and clear pending utterances."""
        self._cancel_evt.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._sd is not None:
            try:
                self._sd.stop()
            except Exception:
                pass
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass

    def _run_word_stepper(
        self,
        words: list[str],
        total_duration_s: float,
        on_word: Callable[[int], None] | None,
        done_evt: threading.Event,
    ) -> threading.Thread | None:
        if on_word is None or not words:
            return None
        durations = compute_word_schedule(words, total_duration_s)

        def _step() -> None:
            for idx, dur in enumerate(durations):
                if self._cancel_evt.is_set() or self._stop.is_set() or done_evt.is_set():
                    return
                try:
                    on_word(idx)
                except Exception:
                    pass
                end_t = time.monotonic() + dur
                while time.monotonic() < end_t:
                    if self._cancel_evt.is_set() or self._stop.is_set() or done_evt.is_set():
                        return
                    time.sleep(min(0.02, max(0.0, end_t - time.monotonic())))

        t = threading.Thread(target=_step, name="eyereader-word-sync", daemon=True)
        t.start()
        return t

    def _speak_once(self, job: _SpeechJob) -> None:
        self._cancel_evt.clear()
        done_evt = threading.Event()

        if self.active_engine == "kokoro" and self._kokoro is not None and self._sd is not None:
            try:
                samples, sr = self._kokoro.create(
                    job.text, voice=self.kokoro_voice, speed=self.speed, lang="en-us"
                )
                total_s = float(len(samples)) / float(max(sr, 1))
                stepper = self._run_word_stepper(job.words, total_s, job.on_word, done_evt)
                self._sd.play(samples, sr)
                self._sd.wait()
                done_evt.set()
                if stepper is not None:
                    stepper.join(timeout=0.3)
                return
            except Exception as exc:
                log.warning("Kokoro synthesis failed (%s); falling back to macOS 'say'", exc)
                self.active_engine = "macos-say" if shutil.which("say") else "noop"

        if self.active_engine == "macos-say":
            cmd = ["say", "-r", str(self.rate_wpm)]
            if self.mac_voice:
                cmd.extend(["-v", self.mac_voice])
            cmd.append(job.text)
            est_s = max(0.3, len(job.words) * (60.0 / max(self.rate_wpm, 80)))
            stepper = self._run_word_stepper(job.words, est_s, job.on_word, done_evt)
            self._proc = subprocess.Popen(cmd)
            self._proc.wait()
            self._proc = None
            done_evt.set()
            if stepper is not None:
                stepper.join(timeout=0.3)

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            self._speak_once(item)

    def beep(self, sound: str = "Tink") -> None:
        """Play a short macOS system sound cue (e.g., Tink when toggling reading ON/OFF)."""
        if sys.platform == "darwin" and shutil.which("afplay"):
            snd = Path(f"/System/Library/Sounds/{sound}.aiff")
            if snd.exists():
                subprocess.Popen(["afplay", str(snd)])

    def stop(self) -> None:
        self._stop.set()
        self.cancel()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
