# ui/menu.py - glass-style dwell menu (hold your finger on a button to select it)

import cv2
import config
from ui import theme as T

AA = cv2.LINE_AA

# ---- Size settings (change these to make the menu bigger or smaller) ----
TEXT_SCALE = 0.38
ICON_SIZE = 7
BTN_RADIUS = 9
PANEL_RADIUS = 12
DOT_R = 11            # size of the color dots
RING_R = 15           # active / progress ring


def spec(label, action, color=None, dwell=None, repeat=False, active=False, icon=None):
    """Describe one button. `action` is a command dict."""
    return dict(label=label, action=action, color=color, dwell=dwell,
                repeat=repeat, active=active, icon=icon)


class Button:
    def __init__(self, rect, s):
        self.x, self.y, self.w, self.h = rect
        self.label = s["label"]
        self.action = s["action"]
        self.color = s["color"]
        self.icon = s["icon"]
        self.dwell = s["dwell"] or config.DWELL_TIME
        self.repeat = s["repeat"]
        self.active = s["active"]
        self.progress = 0.0
        self.armed = True

    def contains(self, p):
        return self.x <= p[0] <= self.x + self.w and self.y <= p[1] <= self.y + self.h


class Menu:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.buttons = []
        self.cache = []        # [(x, y, layer, mask)] one per panel
        self.hover = None

    # ---------- Build (only runs when the menu changes) ----------
    def build(self, left_specs, right_specs, left_title="", right_title=""):
        self.buttons = []
        self.cache = []
        self.hover = None
        for side, specs, title in (("left", left_specs, left_title),
                                   ("right", right_specs, right_title)):
            if not specs:
                continue
            x = config.PANEL_MARGIN if side == "left" else \
                self.w - config.PANEL_MARGIN - config.PANEL_WIDTH
            top = config.PANEL_TOP
            y = top
            btns = []
            for s in specs:
                b = Button((x, y, config.PANEL_WIDTH, config.BUTTON_HEIGHT), s)
                btns.append(b)
                y += config.BUTTON_HEIGHT + config.BUTTON_GAP
            self.buttons.extend(btns)
            bottom = y - config.BUTTON_GAP
            rect = (x - 6, top - 24, config.PANEL_WIDTH + 12, bottom - top + 24 + 8)
            self.cache.append(self._render_panel(rect, title, btns))

    def _render_panel(self, rect, title, btns):
        px, py, pw, ph = rect
        layer, mask = T.make_layer(pw, ph, PANEL_RADIUS)
        T.fill_rr(layer, 0, 0, pw, ph, PANEL_RADIUS, T.PANEL)
        T.stroke_rr(layer, 0, 0, pw, ph, PANEL_RADIUS, T.PANEL_LINE, 1)
        T.put(layer, title, 10, 17, 0.36, T.MUTED, 1)
        for b in btns:
            self._draw_static(layer, b, b.x - px, b.y - py)
        return (px, py, layer, mask)

    def _draw_static(self, layer, b, ox, oy):
        cx, cy = ox + b.w // 2, oy + b.h // 2
        T.fill_rr(layer, ox, oy, b.w, b.h, BTN_RADIUS, T.BTN_ACTIVE if b.active else T.BTN)
        if b.color is not None:
            cv2.circle(layer, (cx, cy), DOT_R, b.color, -1, AA)
            if b.active:
                cv2.circle(layer, (cx, cy), RING_R, T.ACCENT, 2, AA)
        else:
            col = T.ACCENT if b.active else T.TEXT
            if b.icon:
                T.icon(layer, b.icon, ox + 18, cy, ICON_SIZE, col, 1)
            tw, th = T.text_size(b.label, TEXT_SCALE, 1)
            T.put(layer, b.label, ox + 34, cy + th // 2, TEXT_SCALE, col, 1)
        T.stroke_rr(layer, ox, oy, b.w, b.h, BTN_RADIUS,
                    T.ACCENT if b.active else T.PANEL_LINE, 2 if b.active else 1)

    def in_panel(self, p):
        """Is the fingertip over the left/right panel strip? (writing is disabled there)"""
        if p is None:
            return False
        pad = config.PANEL_MARGIN + config.PANEL_WIDTH + 10
        return p[0] < pad or p[0] > self.w - pad

    # ---------- Logic ----------
    def update(self, tip, dt):
        """Call every frame. Returns the action of a button that was just selected."""
        hovered = None
        if tip is not None:
            for b in self.buttons:
                if b.contains(tip):
                    hovered = b
                    break

        fired = None
        for b in self.buttons:
            if b is hovered:
                if b.armed:
                    b.progress += dt / b.dwell
                    if b.progress >= 1.0:
                        fired = b
                        b.progress = 0.0
                        if not b.repeat:
                            b.armed = False      # must leave the button before it fires again
            else:
                b.progress = max(0.0, b.progress - dt * 2)
                b.armed = True

        self.hover = hovered
        return fired.action if fired else None

    # ---------- Drawing ----------
    def draw(self, img):
        for x, y, layer, mask in self.cache:
            T.blit(img, layer, mask, x, y, 0.85)
        # Only hovered / in-progress buttons are redrawn every frame
        for b in self.buttons:
            if b.progress > 0 or b is self.hover:
                self._draw_dynamic(img, b)
        return img

    def _draw_dynamic(self, img, b):
        hovered = b is self.hover
        cx, cy = b.x + b.w // 2, b.y + b.h // 2
        if b.color is not None:
            if hovered:
                cv2.circle(img, (cx, cy), RING_R - 1, T.TEXT, 1, AA)
            if b.progress > 0:
                cv2.ellipse(img, (cx, cy), (RING_R, RING_R), -90, 0,
                            int(360 * min(b.progress, 1.0)), T.TEXT, 3, AA)
        else:
            fw = int(b.w * min(b.progress, 1.0))
            if fw > 6:
                T.fill_rr(img, b.x, b.y, fw, b.h, BTN_RADIUS, T.ACCENT, 0.45)
            if hovered:
                T.stroke_rr(img, b.x, b.y, b.w, b.h, BTN_RADIUS, T.TEXT, 2)

    def draw_pointer(self, img, tip, mode="idle"):
        """mode: idle | write | erase | eraser_ready"""
        if tip is None:
            return img
        if self.hover is not None:
            p = min(self.hover.progress, 1.0)
            cv2.circle(img, tip, 6, T.TEXT, -1, AA)
            cv2.circle(img, tip, 20, (90, 90, 90), 2, AA)
            if p > 0:
                cv2.ellipse(img, tip, (20, 20), -90, 0, int(360 * p), T.ACCENT, 4, AA)
        elif mode == "erase":
            cv2.circle(img, tip, config.ERASER_RADIUS, T.DANGER, 2, AA)
            cv2.circle(img, tip, 4, T.DANGER, -1, AA)
        elif mode == "eraser_ready":
            cv2.circle(img, tip, config.ERASER_RADIUS, T.TEXT, 1, AA)
            cv2.circle(img, tip, 4, T.TEXT, -1, AA)
        elif mode == "write":
            cv2.circle(img, tip, 7, T.DANGER, -1, AA)
            cv2.circle(img, tip, 13, T.TEXT, 1, AA)
        else:
            cv2.circle(img, tip, 6, T.GOOD, -1, AA)
            cv2.circle(img, tip, 12, T.TEXT, 1, AA)
        return img
