# modules/air_writing/neon_writer.py - neon glow air writing (colors, thickness, eraser)

import cv2
import numpy as np
import config


def _core_of(color):
    """Color of the bright line in the middle of the neon (a lighter version of it)."""
    return tuple(int(c + (255 - c) * 0.85) for c in color)


class NeonWriter:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.strokes = []       # each stroke = {"pts", "color", "core", "thick"}
        self.current = None

        self.color = config.NEON_COLOR
        self.core_color = _core_of(self.color)
        self.thickness = config.LINE_THICKNESS

        self.neon = np.zeros((height, width, 3), np.uint8)
        self.core_layer = np.zeros((height, width, 3), np.uint8)

        # Vignette: slightly darker edges so the neon stands out
        ys, xs = np.ogrid[:height, :width]
        d = np.sqrt(((xs - width / 2) / (width / 2)) ** 2 +
                    ((ys - height / 2) / (height / 2)) ** 2)
        v = np.clip(1.0 - 0.25 * d, 0.65, 1.0)
        self.vig = np.dstack([(v * 255).astype(np.uint8)] * 3)

    # ---------- Style ----------
    def set_color(self, color):
        self.color = color
        self.core_color = _core_of(color)
        self.current = None          # a new color starts a new stroke

    def change_thickness(self, delta):
        self.thickness = int(np.clip(self.thickness + delta,
                                     config.MIN_THICKNESS, config.MAX_THICKNESS))
        self.current = None
        return self.thickness

    # ---------- Update ----------
    def update(self, tip, writing):
        """tip = fingertip (x, y) or None. writing = whether the pen is down."""
        if tip is None or not writing:
            self.current = None
            return

        if self.current is None:
            s = {"pts": [tip], "color": self.color,
                 "core": self.core_color, "thick": self.thickness}
            self.strokes.append(s)
            self.current = s
            self._dot(tip, s)
        else:
            last = self.current["pts"][-1]
            if abs(tip[0] - last[0]) + abs(tip[1] - last[1]) < 3:
                return                # ignore tiny jitter
            self._seg(last, tip, self.current)
            self.current["pts"].append(tip)

    # ---------- Eraser ----------
    def erase_at(self, p, radius):
        """Erase all neon within `radius` of point p. Returns True if anything was erased."""
        r2 = radius * radius
        changed = False
        new = []
        for s in self.strokes:
            pts = s["pts"]
            keep = [((x - p[0]) ** 2 + (y - p[1]) ** 2) > r2 for x, y in pts]
            if all(keep):
                new.append(s)
                continue
            changed = True
            run = []
            for pt, k in zip(pts, keep):
                if k:
                    run.append(pt)
                elif run:
                    new.append({**s, "pts": run})
                    run = []
            if run:
                new.append({**s, "pts": run})
        if changed:
            self.strokes = new
            self.current = None
            self._redraw_all()
        return changed

    # ---------- Drawing helpers ----------
    def _dot(self, p, s):
        r = max(1, s["thick"] // 2)
        cv2.circle(self.neon, p, r, s["color"], -1, cv2.LINE_AA)
        cv2.circle(self.core_layer, p, max(1, r // 3), s["core"], -1, cv2.LINE_AA)

    def _seg(self, p1, p2, s):
        cv2.line(self.neon, p1, p2, s["color"], s["thick"], cv2.LINE_AA)
        cv2.line(self.core_layer, p1, p2, s["core"], max(2, s["thick"] // 3), cv2.LINE_AA)

    def _redraw_all(self):
        self.neon[:] = 0
        self.core_layer[:] = 0
        for s in self.strokes:
            pts = s["pts"]
            if len(pts) == 1:
                self._dot(pts[0], s)
            for a, b in zip(pts, pts[1:]):
                self._seg(a, b, s)

    # ---------- Controls ----------
    def clear(self):
        """Erase everything (next word)."""
        self.strokes.clear()
        self.current = None
        self.neon[:] = 0
        self.core_layer[:] = 0

    def undo(self):
        """Remove the last stroke."""
        if self.strokes:
            self.strokes.pop()
        self.current = None
        self._redraw_all()

    def has_content(self):
        return len(self.strokes) > 0

    # ---------- Render ----------
    def render(self, frame):
        """Return the frame with the neon glow drawn on top."""
        out = cv2.multiply(frame, self.vig, scale=1 / 255.0)
        if not self.strokes:
            return out

        # Blur a small copy, then scale it up (much faster than blurring full size)
        scale = 6
        sw, sh = self.w // scale, self.h // scale
        small = cv2.resize(self.neon, (sw, sh), interpolation=cv2.INTER_AREA)
        g1 = cv2.GaussianBlur(small, (5, 5), 0)
        g2 = cv2.GaussianBlur(small, (15, 15), 0)
        glow = cv2.resize(cv2.add(g1, g2), (self.w, self.h),
                          interpolation=cv2.INTER_LINEAR)

        out = cv2.add(out, glow)
        out = cv2.add(out, self.neon)
        out = cv2.add(out, self.core_layer)
        return out
