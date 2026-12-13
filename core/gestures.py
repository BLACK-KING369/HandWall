# core/gestures.py - recognise gestures from hand landmarks

import math
from core.hand_tracker import Hand
import config

# Gesture names
WRITE = "WRITE"     # index finger only
PAUSE = "PAUSE"     # index + middle (peace sign)
PINCH = "PINCH"     # thumb and index touching
FIST = "FIST"       # closed fist
OPEN = "OPEN"       # fully open hand
NONE = "NONE"


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_size(hand):
    """Palm size (wrist to middle finger base). Used to normalise distances."""
    return _dist(hand.norm(Hand.WRIST), hand.norm(9)) + 1e-6


def fingers_up(hand):
    """
    [thumb, index, middle, ring, pinky] -> True if the finger is extended.
    Works with the hand in any orientation.
    """
    wrist = hand.norm(Hand.WRIST)

    # Thumb: extended if its tip is farther from the pinky base than its joint
    pinky_base = hand.norm(17)
    thumb_open = _dist(hand.norm(4), pinky_base) > _dist(hand.norm(3), pinky_base)

    # Other fingers: extended if the tip is farther from the wrist than the PIP joint
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    others = [_dist(hand.norm(t), wrist) > _dist(hand.norm(p), wrist)
              for t, p in zip(tips, pips)]

    return [thumb_open] + others


def pinch_ratio(hand):
    """Thumb-tip to index-tip distance, divided by palm size."""
    d = _dist(hand.norm(Hand.THUMB_TIP), hand.norm(Hand.INDEX_TIP))
    return d / hand_size(hand)


def is_pinching(hand):
    return pinch_ratio(hand) < config.PINCH_THRESHOLD


def detect(hand):
    """Return the gesture of one hand."""
    if hand is None:
        return NONE

    thumb, index, middle, ring, pinky = fingers_up(hand)

    if is_pinching(hand):
        return PINCH
    if index and not middle and not ring and not pinky:
        return WRITE
    if index and middle and not ring and not pinky:
        return PAUSE
    if not index and not middle and not ring and not pinky:
        return FIST
    if index and middle and ring and pinky:
        return OPEN
    return NONE


def palm_center(hand):
    """Palm center (normalized x, y)."""
    return hand.norm(Hand.PALM_CENTER)


class MotionTracker:
    """
    Tracks how fast one hand moves (delta per frame). Used to rotate the 3D model.
    Call update() every frame; reset() when the hand is gone.
    """

    def __init__(self, smoothing=0.5):
        self.prev = None
        self.smoothing = smoothing
        self.dx = 0.0
        self.dy = 0.0

    def update(self, hand):
        if hand is None:
            self.reset()
            return 0.0, 0.0
        cur = palm_center(hand)
        if self.prev is None:
            self.prev = cur
            return 0.0, 0.0
        raw_dx = cur[0] - self.prev[0]
        raw_dy = cur[1] - self.prev[1]
        self.dx = self.smoothing * self.dx + (1 - self.smoothing) * raw_dx
        self.dy = self.smoothing * self.dy + (1 - self.smoothing) * raw_dy
        self.prev = cur
        return self.dx, self.dy

    def reset(self):
        self.prev = None
        self.dx = self.dy = 0.0


class ZoomTracker:
    """
    Change in distance between two hands. update() returns a positive value
    while the hands move apart (zoom in) and a negative one when they close in.
    """

    def __init__(self):
        self.prev = None

    def update(self, hands):
        if len(hands) < 2:
            self.prev = None
            return 0.0
        d = _dist(palm_center(hands[0]), palm_center(hands[1]))
        if self.prev is None:
            self.prev = d
            return 0.0
        change = d - self.prev
        self.prev = d
        return change

    def reset(self):
        self.prev = None
