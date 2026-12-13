# ui/overlay.py - top bar, bottom hint and toast messages (cached for speed)

import time
import cv2
from ui import theme as T


class Overlay:
    def __init__(self):
        self.msg = ""
        self.msg_until = 0.0
        self._top = {}        # (mode, width) -> (layer, mask)
        self._hint = None

    def toast(self, text, seconds=2.5):
        """Show a short message at the bottom center."""
        self.msg = text
        self.msg_until = time.time() + seconds

    # ---------- Cached parts ----------
    def _top_bar(self, w, mode):
        key = (mode, w)
        if key not in self._top:
            lw, lh = w - 16, 30
            layer, mask = T.make_layer(lw, lh, 12)
            T.fill_rr(layer, 0, 0, lw, lh, 12, T.PANEL)
            T.stroke_rr(layer, 0, 0, lw, lh, 12, T.PANEL_LINE, 1)
            T.put(layer, "HANDWALL", 14, 21, 0.55, T.ACCENT, 1)
            x = 130
            for name, k in (("WRITE", "write"), ("3D", "3d")):
                tw, _ = T.text_size(name, 0.4, 1)
                pw = tw + 22
                on = mode == k
                T.fill_rr(layer, x, 5, pw, 20, 9, T.ACCENT if on else T.BTN)
                T.put_center(layer, name, x + pw / 2, 15, 0.4,
                             T.DARK if on else T.MUTED, 1)
                x += pw + 6
            self._top[key] = (layer, mask)
        return self._top[key]

    def _hint_bar(self, w, h, text):
        c = self._hint
        if c is None or c[0] != text or c[1] != w or c[2] != h:
            tw, _ = T.text_size(text, 0.38, 1)
            pw = tw + 30
            layer, mask = T.make_layer(pw, 24, 11)
            T.fill_rr(layer, 0, 0, pw, 24, 11, T.PANEL)
            T.stroke_rr(layer, 0, 0, pw, 24, 11, T.PANEL_LINE, 1)
            T.put_center(layer, text, pw / 2, 12, 0.38, T.MUTED, 1)
            self._hint = (text, w, h, layer, mask, (w - pw) // 2, h - 34)
        return self._hint

    # ---------- Dynamic parts ----------
    def _pill(self, img, text, x_right, y, color=None):
        """Small status pill, drawn right-to-left. Returns the next x position."""
        tw, _ = T.text_size(text, 0.4, 1)
        pw = tw + 18 + (14 if color else 0)
        x = x_right - pw
        T.fill_rr(img, x, y, pw, 20, 9, T.BTN, 0.9)
        tx = x + pw / 2
        if color:
            cv2.circle(img, (int(x + 11), y + 10), 4, color, -1, cv2.LINE_AA)
            tx += 6
        T.put_center(img, text, tx, y + 10, 0.4, T.TEXT, 1)
        return x - 6

    def draw(self, img, mode, fps, hint="", chips=()):
        h, w = img.shape[:2]

        layer, mask = self._top_bar(w, mode)
        T.blit(img, layer, mask, 8, 6, 0.85)

        xr = w - 20
        xr = self._pill(img, f"{fps:.0f} FPS", xr, 11)
        for text, color in reversed(list(chips)):
            xr = self._pill(img, text, xr, 11, color)

        if hint:
            _, _, _, layer, mask, x, y = self._hint_bar(w, h, hint)
            T.blit(img, layer, mask, x, y, 0.85)

        if time.time() < self.msg_until:
            tw, _ = T.text_size(self.msg, 0.6, 1)
            pw = tw + 36
            px = (w - pw) // 2
            T.fill_rr(img, px, h - 78, pw, 32, 15, T.PANEL, 0.85)
            T.stroke_rr(img, px, h - 78, pw, 32, 15, T.ACCENT, 1)
            T.put_center(img, self.msg, w / 2, h - 62, 0.6, T.ACCENT, 1)
        return img
