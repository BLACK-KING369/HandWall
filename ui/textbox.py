# ui/textbox.py - text box where you type the name of the 3D model to generate

import time
import cv2
import config
from ui import theme as T

VISIBLE_CHARS = 22


class PromptBox:
    def __init__(self, x, y, w, h=30):
        self.x, self.y, self.w, self.h = int(x), int(y), int(w), int(h)
        self.go_w = 46
        self.text = ""
        self.focused = False
        self.focus_p = 0.0
        self.go_p = 0.0

    def _in(self, p, x0, x1):
        return x0 <= p[0] <= x1 and self.y <= p[1] <= self.y + self.h

    # ---------- Select with the finger ----------
    def update(self, tip, dt):
        """Returns "focus", "submit" or None."""
        text_x1 = self.x + self.w - self.go_w
        in_text = tip is not None and self._in(tip, self.x, text_x1)
        in_go = tip is not None and self._in(tip, text_x1, self.x + self.w)
        event = None

        if in_text and not self.focused:
            self.focus_p += dt / config.PROMPT_DWELL
        else:
            self.focus_p = max(0.0, self.focus_p - dt * 2)
        if self.focus_p >= 1.0:
            self.focus_p = 0.0
            self.focused = True
            event = "focus"

        if in_go and self.text.strip():
            self.go_p += dt / config.PROMPT_DWELL
        else:
            self.go_p = max(0.0, self.go_p - dt * 2)
        if self.go_p >= 1.0:
            self.go_p = 0.0
            event = "submit"
        return event

    # ---------- Typing on the keyboard ----------
    def key(self, code):
        """Returns "submit", "cancel" or None."""
        if code in (13, 10):
            return "submit"
        if code == 27:
            self.focused = False
            return "cancel"
        if code in (8, 127):
            self.text = self.text[:-1]
        elif 32 <= code <= 126 and len(self.text) < config.PROMPT_MAX_LEN:
            self.text += chr(code)
        return None

    def take(self):
        """Return the typed name and clear the box."""
        t = " ".join(self.text.split())
        self.text = ""
        self.focused = False
        return t

    # ---------- Draw ----------
    def draw(self, img, status=""):
        x, y, w, h = self.x, self.y, self.w, self.h
        gx = x + w - self.go_w

        T.put(img, "AI 3D MODEL", x + 2, y - 8, 0.4, T.MUTED, 1)
        T.fill_rr(img, x, y, w, h, 9, T.PANEL, 0.8)
        if self.focus_p > 0:
            T.fill_rr(img, x, y, int((w - self.go_w) * min(self.focus_p, 1.0)),
                      h, 9, T.ACCENT, 0.35)
        T.stroke_rr(img, x, y, w, h, 9,
                    T.ACCENT if self.focused else T.PANEL_LINE,
                    2 if self.focused else 1)

        ready = bool(self.text.strip())
        T.fill_rr(img, gx + 2, y + 2, self.go_w - 4, h - 4, 7,
                  T.ACCENT if ready else T.BTN, 0.9 if ready else 0.7)
        if self.go_p > 0:
            T.fill_rr(img, gx + 2, y + 2, int((self.go_w - 4) * min(self.go_p, 1.0)),
                      h - 4, 7, T.TEXT, 0.7)
        T.put_center(img, "GO", gx + self.go_w / 2, y + h / 2, 0.45,
                     T.DARK if ready else T.MUTED, 1)

        cursor = "|" if (self.focused and int(time.time() * 2) % 2 == 0) else ""
        ty = y + h / 2 + 5
        if self.text:
            shown = self.text if len(self.text) <= VISIBLE_CHARS \
                else ".." + self.text[-VISIBLE_CHARS:]
            T.put(img, shown + cursor, x + 10, ty, 0.42, T.TEXT, 1)
        elif self.focused:
            T.put(img, cursor, x + 10, ty, 0.42, T.TEXT, 1)
        else:
            T.put(img, "hold finger here / press T", x + 10, ty, 0.4, T.MUTED, 1)

        if status:
            col = T.DANGER if status.startswith("Error") else T.MUTED
            T.put(img, status[:48], x + 2, y + h + 18, 0.4, col, 1)
