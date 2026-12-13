# core/camera.py - camera on/off and frame reading

import cv2
import config


class Camera:
    def __init__(self):
        self.cap = None

        # Try the configured index first, then the others
        indexes = [config.CAMERA_INDEX] + [i for i in range(3) if i != config.CAMERA_INDEX]

        for idx in indexes:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)   # better on Windows
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    self.cap = cap
                    print(f"[Camera] Using camera index {idx}")
                    break
            cap.release()

        if self.cap is None:
            raise RuntimeError(
                "No camera found. Check: (1) Windows Settings > Privacy > Camera: "
                "'Let desktop apps access your camera' must be ON, "
                "(2) Zoom/Teams/browser must not be using the camera."
            )

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    def read(self):
        """Return one BGR frame, or None if reading failed."""
        ok, frame = self.cap.read()
        if not ok:
            return None
        if config.MIRROR:
            frame = cv2.flip(frame, 1)
        return frame

    @property
    def size(self):
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()
