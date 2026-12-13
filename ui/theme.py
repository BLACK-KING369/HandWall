# ui/theme.py - colors, rounded boxes, text and icons

import math
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_DUPLEX
AA = cv2.LINE_AA

ACCENT = (255, 214, 64)       # BGR: sky blue
PANEL = (34, 28, 26)
PANEL_LINE = (96, 86, 80)
BTN = (52, 44, 40)
BTN_HOVER = (82, 70, 64)
BTN_ACTIVE = (84, 66, 36)
TEXT = (245, 245, 245)
MUTED = (178, 172, 166)
DANGER = (90, 90, 255)
GOOD = (130, 255, 150)
DARK = (30, 24, 20)


# ---------- Rounded rectangle ----------
def rr_poly(x, y, w, h, r):
    r = max(1, min(r, w // 2, h // 2))
    pts = []
    for cx, cy, a0 in ((x + r, y + r, 180), (x + w - r, y + r, 270),
                       (x + w - r, y + h - r, 0), (x + r, y + h - r, 90)):
        for a in range(a0, a0 + 91, 15):
            t = math.radians(a)
            pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    return np.array(pts, np.int32)


def fill_rr(img, x, y, w, h, r, color, alpha=1.0):
    """Filled rounded box, optionally semi-transparent."""
    H, W = img.shape[:2]
    x0, y0 = max(int(x), 0), max(int(y), 0)
    x1, y1 = min(int(x + w), W), min(int(y + h), H)
    if x1 <= x0 or y1 <= y0:
        return
    pts = rr_poly(int(x), int(y), int(w), int(h), r) - np.array([x0, y0], np.int32)
    roi = img[y0:y1, x0:x1]
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    fill = np.empty_like(roi)
    fill[:] = color
    blended = cv2.addWeighted(roi, 1 - alpha, fill, alpha, 0)
    m = mask > 0
    roi[m] = blended[m]


def stroke_rr(img, x, y, w, h, r, color, thick=1):
    cv2.polylines(img, [rr_poly(int(x), int(y), int(w), int(h), r)], True, color, thick, AA)


# ---------- Text ----------
def text_size(s, scale=0.6, thick=1):
    (w, h), _ = cv2.getTextSize(s, FONT, scale, thick)
    return w, h


def put(img, s, x, y, scale=0.6, color=TEXT, thick=1):
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, thick, AA)


def put_center(img, s, cx, cy, scale=0.6, color=TEXT, thick=1):
    w, h = text_size(s, scale, thick)
    put(img, s, cx - w / 2, cy + h / 2, scale, color, thick)


# ---------- Icons ----------
def icon(img, name, cx, cy, s=11, color=TEXT, t=2):
    if name == "plus":
        cv2.line(img, (cx - s, cy), (cx + s, cy), color, t, AA)
        cv2.line(img, (cx, cy - s), (cx, cy + s), color, t, AA)

    elif name == "minus":
        cv2.line(img, (cx - s, cy), (cx + s, cy), color, t, AA)

    elif name in ("cycle", "undo"):
        start, end = (40, 330) if name == "cycle" else (200, 360)
        cv2.ellipse(img, (cx, cy), (s, s), 0, start, end, color, t, AA)
        a = math.radians(end)
        tx, ty = cx + s * math.cos(a), cy + s * math.sin(a)
        dx, dy = -math.sin(a), math.cos(a)          # direction of the arc
        px, py = dy, -dx
        tri = np.array([(tx + dx * 7, ty + dy * 7),
                        (tx + px * 6, ty + py * 6),
                        (tx - px * 6, ty - py * 6)], np.int32)
        cv2.fillPoly(img, [tri], color, AA)

    elif name == "trash":
        cv2.rectangle(img, (cx - int(s * .6), cy - int(s * .3)),
                      (cx + int(s * .6), cy + s), color, t, AA)
        cv2.line(img, (cx - s, cy - int(s * .5)), (cx + s, cy - int(s * .5)), color, t, AA)
        cv2.line(img, (cx - 4, cy - int(s * .85)), (cx + 4, cy - int(s * .85)), color, t, AA)

    elif name == "save":
        cv2.rectangle(img, (cx - s, cy - s), (cx + s, cy + s), color, t, AA)
        cv2.rectangle(img, (cx - int(s * .5), cy - s), (cx + int(s * .5), cy - int(s * .2)), color, 1, AA)
        cv2.rectangle(img, (cx - int(s * .55), cy + int(s * .15)),
                      (cx + int(s * .55), cy + s), color, 1, AA)

    elif name == "eraser":
        ang = math.radians(-35)
        pts = []
        for dx, dy in ((-s, -s * .5), (s, -s * .5), (s, s * .5), (-s, s * .5)):
            pts.append((cx + dx * math.cos(ang) - dy * math.sin(ang),
                        cy + dx * math.sin(ang) + dy * math.cos(ang)))
        cv2.polylines(img, [np.int32(pts)], True, color, t, AA)
        a = (pts[0][0] * .6 + pts[1][0] * .4, pts[0][1] * .6 + pts[1][1] * .4)
        b = (pts[3][0] * .6 + pts[2][0] * .4, pts[3][1] * .6 + pts[2][1] * .4)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, 1, AA)

    elif name == "pen":
        cv2.line(img, (cx - s, cy + s), (cx + s, cy - s), color, t + 1, AA)
        cv2.circle(img, (cx - s, cy + s), 2, color, -1, AA)

    elif name == "cube":
        pts = [(cx + s * math.cos(math.radians(a)), cy + s * math.sin(math.radians(a)))
               for a in (-90, -30, 30, 90, 150, 210)]
        cv2.polylines(img, [np.int32(pts)], True, color, t, AA)
        for a in (30, 150, 270):
            cv2.line(img, (cx, cy),
                     (int(cx + s * math.cos(math.radians(a))), int(cy + s * math.sin(math.radians(a)))),
                     color, 1, AA)

    elif name == "camera":
        cv2.rectangle(img, (cx - s, cy - int(s * .6)), (cx + s, cy + int(s * .7)), color, t, AA)
        cv2.circle(img, (cx, cy + 1), int(s * .4), color, t, AA)


# ---------- Cache helpers (draw once, paste every frame) ----------
def make_layer(w, h, r):
    """Empty layer plus a rounded mask. Build once, reuse every frame."""
    layer = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [rr_poly(0, 0, w, h, r)], 255)
    return layer, mask


def blit(img, layer, mask, x, y, alpha=0.85):
    """Paste a cached layer onto img, slightly transparent, only inside its mask."""
    H, W = img.shape[:2]
    h, w = layer.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    sx, sy = x0 - x, y0 - y
    lay = layer[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
    m = mask[sy:sy + (y1 - y0), sx:sx + (x1 - x0)] > 0
    roi = img[y0:y1, x0:x1]
    blended = cv2.addWeighted(roi, 1 - alpha, lay, alpha, 0)
    np.copyto(roi, blended, where=m[:, :, None])
