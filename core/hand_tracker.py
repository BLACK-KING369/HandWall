# core/hand_tracker.py - MediaPipe hand landmarks (runs in a background thread)

import threading
import cv2
import mediapipe as mp
import config

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

TRACK_W, TRACK_H = 480, 270     # tracking runs on this smaller image


class Hand:
    """One detected hand."""

    def __init__(self, landmarks, label, width, height):
        self.landmarks = landmarks      # 21 points, x/y/z in the 0..1 range
        self.label = label              # "Left" or "Right"
        self.width = width
        self.height = height

    def px(self, idx):
        """Pixel position (x, y) of a landmark."""
        lm = self.landmarks[idx]
        return int(lm.x * self.width), int(lm.y * self.height)

    def norm(self, idx):
        """Normalized position (x, y) of a landmark (0..1)."""
        lm = self.landmarks[idx]
        return lm.x, lm.y

    # Useful landmark indexes
    THUMB_TIP = 4
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    RING_TIP = 16
    PINKY_TIP = 20
    WRIST = 0
    PALM_CENTER = 9      # base of the middle finger, near the palm center


class HandTracker:
    def __init__(self):
        self.hands = mp_hands.Hands(
            max_num_hands=config.MAX_HANDS,
            model_complexity=0,                  # lightweight model = faster
            min_detection_confidence=config.DETECTION_CONF,
            min_tracking_confidence=config.TRACKING_CONF,
        )
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._frame = None          # newest small frame waiting for the worker
        self._result = None         # newest result from the worker
        self._running = True

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    # ---------- Worker thread ----------
    def _worker(self):
        while self._running:
            self._event.wait(timeout=0.2)
            self._event.clear()
            with self._lock:
                small = self._frame
                self._frame = None
            if small is None:
                continue
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            try:
                res = self.hands.process(rgb)
            except Exception as e:
                print("[HandTracker] error:", e)
                continue
            with self._lock:
                self._result = res

    # ---------- Main thread (non-blocking) ----------
    def process(self, frame):
        """Hand the newest frame to the worker and return the latest known hands."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (TRACK_W, TRACK_H), interpolation=cv2.INTER_AREA)
        with self._lock:
            self._frame = small
            res = self._result
        self._event.set()

        hands = []
        if res is not None and res.multi_hand_landmarks:
            for lms, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
                label = handed.classification[0].label
                hands.append(Hand(lms.landmark, label, w, h))
        return hands

    def draw(self, frame):
        """Draw the hand skeleton on a frame (debug / 3D mode)."""
        with self._lock:
            res = self._result
        if res and res.multi_hand_landmarks:
            for lms in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, lms, mp_hands.HAND_CONNECTIONS)
        return frame

    def close(self):
        self._running = False
        self._event.set()
        self._thread.join(timeout=1.0)
        self.hands.close()
