# modules/viewer3d/controller.py - rotate and zoom the 3D model with hand gestures

import math
import cv2
from core import gestures

GRAB = (gestures.PINCH, gestures.FIST)   # these gestures count as "grabbing" the model
ROTATE_GAIN = 2.5 * math.pi               # hand travel across the screen -> rotation
ZOOM_GAIN = 1.5                           # higher = faster zoom
MAX_STEP = 1.08                           # max zoom change per frame (prevents jumps)


class Controller:
    def __init__(self, renderer):
        self.r = renderer
        self.motion = gestures.MotionTracker(smoothing=0.4)
        self.prev_dist = None
        self.status = "IDLE"
        self._points = []        # grabbing-hand positions, for visual feedback

    def update(self, hands):
        """Call every frame. Rotates or zooms the renderer based on the hands."""
        grabbing = [h for h in hands if gestures.detect(h) in GRAB]
        self._points = [
            (int(gestures.palm_center(h)[0] * self.r.w),
             int(gestures.palm_center(h)[1] * self.r.h))
            for h in grabbing
        ]

        if len(grabbing) >= 2:
            self._zoom(grabbing[0], grabbing[1])
        elif len(grabbing) == 1:
            self._rotate(grabbing[0])
        else:
            self.motion.reset()
            self.prev_dist = None
            self.status = "IDLE"

    def _rotate(self, hand):
        self.prev_dist = None
        dx, dy = self.motion.update(hand)
        self.r.rotate(dx * ROTATE_GAIN, dy * ROTATE_GAIN)
        self.status = "ROTATE"

    def _zoom(self, a, b):
        self.motion.reset()
        pa, pb = gestures.palm_center(a), gestures.palm_center(b)
        d = math.hypot(pa[0] - pb[0], pa[1] - pb[1])

        if self.prev_dist is not None and self.prev_dist > 1e-4:
            ratio = (d / self.prev_dist) ** ZOOM_GAIN
            ratio = max(1 / MAX_STEP, min(MAX_STEP, ratio))
            self.r.zoom_by(ratio)
        self.prev_dist = d
        self.status = "ZOOM"

    def draw_feedback(self, img):
        """Ring on each grabbing hand, and a line between them while zooming."""
        for p in self._points:
            cv2.circle(img, p, 14, (0, 255, 255), 3, cv2.LINE_AA)
        if len(self._points) >= 2:
            cv2.line(img, self._points[0], self._points[1], (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, self.status, (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 255), 2, cv2.LINE_AA)
        return img
