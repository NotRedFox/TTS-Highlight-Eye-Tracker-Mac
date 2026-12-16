"""Transparent click-through macOS AppKit overlay for word highlights and gaze dot."""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass

from .text_source import Rect, get_screen_size

log = logging.getLogger("eyereader.overlay")


@dataclass
class OverlayState:
    highlight: Rect | None = None
    gaze_xy: tuple[float, float] | None = None
    caption: str = ""
    reading_on: bool = False
    show_gaze_dot: bool = False


class OverlayWindow:
    """Borderless floating macOS overlay excluded from screen capture (NSWindowSharingNone)."""

    def __init__(
        self,
        show_gaze_dot: bool = False,
        padding_px: float = 4.0,
        corner_radius: float = 6.0,
        show_caption: bool = True,
    ):
        self.state = OverlayState(show_gaze_dot=show_gaze_dot)
        self.padding_px = padding_px
        self.corner_radius = corner_radius
        self.show_caption = show_caption
        self._window = None
        self._view = None
        self._app = None
        self._screen_h: float = 900.0

    def start(self) -> bool:
        if sys.platform != "darwin":
            return False
        try:
            import AppKit
            import Foundation

            sw, sh = get_screen_size()
            self._screen_h = float(sh)

            app = AppKit.NSApplication.sharedApplication()
            app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
            self._app = app

            overlay_ref = self

            class _OverlayView(AppKit.NSView):
                def drawRect_(self, _dirty_rect):
                    AppKit.NSColor.clearColor().set()
                    AppKit.NSRectFill(self.bounds())

                    st = overlay_ref.state
                    h_total = overlay_ref._screen_h

                    if st.highlight is not None:
                        r = st.highlight
                        pad = overlay_ref.padding_px
                        ns_rect = Foundation.NSMakeRect(
                            r.x - pad,
                            h_total - (r.y + r.h) - pad,
                            r.w + 2 * pad,
                            r.h + 2 * pad,
                        )
                        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                            ns_rect, overlay_ref.corner_radius, overlay_ref.corner_radius
                        )
                        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(
                            1.0, 0.85, 0.15, 0.28
                        ).setFill()
                        path.fill()
                        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(
                            1.0, 0.72, 0.0, 0.85
                        ).setStroke()
                        path.setLineWidth_(2.0)
                        path.stroke()

                    if st.show_gaze_dot and st.gaze_xy is not None:
                        gx, gy = st.gaze_xy
                        dot_r = 7.0
                        dot_rect = Foundation.NSMakeRect(
                            gx - dot_r, h_total - gy - dot_r, dot_r * 2.0, dot_r * 2.0
                        )
                        dot = AppKit.NSBezierPath.bezierPathWithOvalInRect_(dot_rect)
                        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(
                            0.95, 0.22, 0.22, 0.80
                        ).setFill()
                        dot.fill()

            frame = Foundation.NSMakeRect(0, 0, sw, sh)
            win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                frame,
                AppKit.NSWindowStyleMaskBorderless,
                AppKit.NSBackingStoreBuffered,
                False,
            )
            win.setOpaque_(False)
            win.setBackgroundColor_(AppKit.NSColor.clearColor())
            win.setIgnoresMouseEvents_(True)
            win.setLevel_(AppKit.NSScreenSaverWindowLevel)
            win.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            )
            # Exclude overlay from Screen Recording / Vision OCR captures!
            win.setSharingType_(AppKit.NSWindowSharingNone)

            view = _OverlayView.alloc().initWithFrame_(frame)
            win.setContentView_(view)
            win.orderFrontRegardless()

            self._window = win
            self._view = view
            log.info("overlay started (NSWindowSharingNone capture exclusion enabled)")
            return True
        except Exception as exc:
            log.warning("overlay unavailable (%s); continuing headless", exc)
            return False

    def update(
        self,
        highlight: Rect | None = None,
        gaze_xy: tuple[float, float] | None = None,
        caption: str | None = None,
        reading_on: bool | None = None,
    ) -> None:
        if highlight is not None:
            self.state.highlight = highlight
        if gaze_xy is not None:
            self.state.gaze_xy = gaze_xy
        if caption is not None:
            self.state.caption = caption
        if reading_on is not None:
            self.state.reading_on = reading_on
        if self._view is not None and threading.current_thread() is threading.main_thread():
            self._view.setNeedsDisplay_(True)
            self.pump_events()

    def clear_highlight(self) -> None:
        self.state.highlight = None
        if self._view is not None:
            self._view.setNeedsDisplay_(True)

    def pump_events(self) -> None:
        """Non-blocking AppKit event pump so the overlay redraws smoothly."""
        if self._app is None:
            return
        try:
            import AppKit
            import Foundation

            while True:
                ev = self._app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                    AppKit.NSEventMaskAny,
                    Foundation.NSDate.distantPast(),
                    Foundation.NSDefaultRunLoopMode,
                    True,
                )
                if ev is None:
                    break
                self._app.sendEvent_(ev)
        except Exception:
            pass

    def close(self) -> None:
        if self._window is not None:
            self._window.close()
            self._window = None
            self._view = None
