"""macOS text extraction: Accessibility API (AXUIElement) + Apple Vision OCR fallback."""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass

log = logging.getLogger("eyereader.text_source")


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + 0.5 * self.w

    @property
    def cy(self) -> float:
        return self.y + 0.5 * self.h

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    def distance_to_point(self, px: float, py: float) -> float:
        dx = max(self.x - px, 0.0, px - self.x2)
        dy = max(self.y - py, 0.0, py - self.y2)
        return float((dx * dx + dy * dy) ** 0.5)


@dataclass
class WordBox:
    text: str
    rect: Rect
    line_index: int = 0
    word_index: int = 0
    confidence: float = 1.0


@dataclass
class TextLine:
    text: str
    rect: Rect
    words: list[WordBox]
    source: str = "ocr"  # "ax" or "ocr"


def get_screen_size() -> tuple[int, int]:
    """Return logical macOS main display size in points."""
    if sys.platform != "darwin":
        return (1440, 900)
    try:
        import Quartz

        bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        return int(bounds.size.width), int(bounds.size.height)
    except Exception:
        return (1440, 900)


def get_mouse_position() -> tuple[float, float]:
    """Return current cursor position in logical top-left screen coordinates."""
    if sys.platform != "darwin":
        return (0.0, 0.0)
    import Quartz

    ev = Quartz.CGEventCreate(None)
    pt = Quartz.CGEventGetLocation(ev)
    return float(pt.x), float(pt.y)


def _split_line_to_words(line_text: str, line_rect: Rect, line_index: int, conf: float = 1.0) -> list[WordBox]:
    """Estimate per-word bounding boxes proportionally across a line rect."""
    tokens = line_text.split()
    if not tokens:
        return []
    total_chars = max(len(line_text), 1)
    words: list[WordBox] = []
    cursor = 0
    for wi, tok in enumerate(tokens):
        pos = line_text.find(tok, cursor)
        if pos < 0:
            pos = cursor
        cursor = pos + len(tok)
        wx = line_rect.x + (pos / total_chars) * line_rect.w
        ww = max(6.0, (len(tok) / total_chars) * line_rect.w)
        words.append(
            WordBox(
                text=tok,
                rect=Rect(wx, line_rect.y, ww, line_rect.h),
                line_index=line_index,
                word_index=wi,
                confidence=conf,
            )
        )
    return words


def query_accessibility_at(px: float, py: float) -> TextLine | None:
    """Query macOS AXUIElement at logical screen coordinates (px, py)."""
    if sys.platform != "darwin":
        return None
    t0 = time.monotonic()
    try:
        import ApplicationServices as AS

        system = AS.AXUIElementCreateSystemWide()
        err, elem = AS.AXUIElementCopyElementAtPosition(system, float(px), float(py), None)
        if err != 0 or elem is None:
            return None

        text = None
        for attr in ("AXValue", "AXTitle", "AXDescription"):
            e2, val = AS.AXUIElementCopyAttributeValue(elem, attr, None)
            if e2 == 0 and isinstance(val, str) and val.strip():
                text = val.strip()
                break
        if not text:
            return None

        # Determine bounding rect if exposed by AX
        rect = Rect(max(0.0, px - 120.0), max(0.0, py - 12.0), 240.0, 24.0)
        e_pos, pos_val = AS.AXUIElementCopyAttributeValue(elem, "AXPosition", None)
        e_sz, sz_val = AS.AXUIElementCopyAttributeValue(elem, "AXSize", None)
        if e_pos == 0 and e_sz == 0 and pos_val is not None and sz_val is not None:
            try:
                ok_p, pt = AS.AXValueGetValue(pos_val, AS.kAXValueCGPointType, None)
                ok_s, sz = AS.AXValueGetValue(sz_val, AS.kAXValueCGSizeType, None)
                if ok_p and ok_s and sz.width > 4 and sz.height > 4:
                    rect = Rect(float(pt.x), float(pt.y), float(sz.width), float(sz.height))
            except Exception:
                pass

        # Pick the line closest to py if multi-line text
        raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        chosen_text = raw_lines[0] if raw_lines else text
        if len(raw_lines) > 1 and rect.h > 0:
            frac = max(0.0, min(0.999, (py - rect.y) / rect.h))
            idx = int(frac * len(raw_lines))
            chosen_text = raw_lines[idx]
            line_h = rect.h / len(raw_lines)
            rect = Rect(rect.x, rect.y + idx * line_h, rect.w, line_h)

        words = _split_line_to_words(chosen_text, rect, line_index=0)
        ms = (time.monotonic() - t0) * 1000.0
        log.debug("accessibility text in %.0f ms: %r", ms, chosen_text[:60])
        return TextLine(text=chosen_text, rect=rect, words=words, source="ax")
    except Exception:
        return None


def capture_screen_ocr(
    fast: bool = False,
    min_confidence: float = 0.3,
    roi_center: tuple[float, float] | None = None,
    roi_size: tuple[float, float] = (440.0, 260.0),
) -> list[TextLine]:
    """Capture main display (or a local crop around roi_center) and run Apple Vision OCR."""
    if sys.platform != "darwin":
        return []
    t0 = time.monotonic()
    try:
        import Quartz
        import Vision

        sw, sh = get_screen_size()
        if roi_center is not None:
            rw_box, rh_box = roi_size
            ox = max(0.0, min(sw - rw_box, roi_center[0] - 0.5 * rw_box))
            oy = max(0.0, min(sh - rh_box, roi_center[1] - 0.5 * rh_box))
            cap_rect = Quartz.CGRectMake(ox, oy, rw_box, rh_box)
            box_w, box_h = rw_box, rh_box
            cg_image = Quartz.CGDisplayCreateImageForRect(Quartz.CGMainDisplayID(), cap_rect)
        else:
            ox, oy = 0.0, 0.0
            box_w, box_h = float(sw), float(sh)
            cg_image = Quartz.CGWindowListCreateImage(
                Quartz.CGRectInfinite,
                Quartz.kCGWindowListOptionOnScreenOnly,
                Quartz.kCGNullWindowID,
                Quartz.kCGWindowImageDefault,
            )
        if cg_image is None:
            log.warning("screen capture returned None (check Screen Recording permission)")
            return []

        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(
            Vision.VNRequestTextRecognitionLevelFast if fast else Vision.VNRequestTextRecognitionLevelAccurate
        )
        req.setUsesLanguageCorrection_(True)

        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, None)
        ok, err = handler.performRequests_error_([req], None)
        if not ok:
            log.warning("Vision OCR failed: %s", err)
            return []

        results = req.results() or []
        lines: list[TextLine] = []
        for idx, obs in enumerate(results):
            cands = obs.topCandidates_(1)
            if not cands:
                continue
            cand = cands[0]
            conf = float(cand.confidence())
            if conf < min_confidence:
                continue
            text = str(cand.string()).strip()
            if not text:
                continue
            bb = obs.boundingBox()
            # Vision coordinates are normalized with bottom-left origin; map back to global top-left points
            rx = float(ox + bb.origin.x * box_w)
            ry = float(oy + (1.0 - bb.origin.y - bb.size.height) * box_h)
            rw = float(bb.size.width * box_w)
            rh = float(bb.size.height * box_h)
            rect = Rect(rx, ry, rw, rh)
            words = _split_line_to_words(text, rect, line_index=idx, conf=conf)
            lines.append(TextLine(text=text, rect=rect, words=words, source="ocr"))

        # Sort top-to-bottom, left-to-right
        lines.sort(key=lambda ln: (round(ln.rect.y / 12.0), ln.rect.x))
        for i, ln in enumerate(lines):
            for w in ln.words:
                w.line_index = i

        ms = (time.monotonic() - t0) * 1000.0
        log.debug("OCR (%s): %d blocks in %.0f ms", "crop" if roi_center else "full", len(lines), ms)
        return lines
    except Exception as exc:
        log.warning("OCR error: %s", exc)
        return []
