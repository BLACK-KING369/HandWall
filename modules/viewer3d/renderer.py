# modules/viewer3d/renderer.py - draws a 3D model with NumPy + OpenCV (no GPU needed)

import numpy as np
import cv2
import config


class Renderer:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.f = height * config.FOCAL_SCALE
        self.cx = width / 2.0
        self.cy = height / 2.0

        # Light direction: from the camera side, upper right
        light = np.array([0.35, 0.45, 0.82])
        self.light = light / np.linalg.norm(light)

        self.reset()

    # ---------- Camera control ----------
    def reset(self):
        self.yaw = 0.5
        self.pitch = -0.35
        self.zoom = 1.0

    def rotate(self, dyaw, dpitch):
        """Angles in radians. dyaw = left/right, dpitch = up/down."""
        self.yaw += dyaw
        self.pitch = float(np.clip(self.pitch + dpitch, -1.5, 1.5))

    def zoom_by(self, factor):
        """factor > 1 zooms in, factor < 1 zooms out."""
        self.zoom = float(np.clip(self.zoom * factor, config.MIN_ZOOM, config.MAX_ZOOM))

    @property
    def distance(self):
        return config.BASE_DISTANCE / self.zoom

    @property
    def inside(self):
        """Is the camera inside the model (inside the unit sphere)?"""
        return self.distance < 1.0

    # ---------- Internals ----------
    def _rotation(self):
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return rx @ ry

    # ---------- Render ----------
    def render(self, model, background=None):
        """Draw the model. `background` is the camera frame (or None for a dark color)."""
        if background is not None:
            img = background.copy()
        else:
            img = np.full((self.h, self.w, 3), (28, 26, 24), np.uint8)

        R = self._rotation()
        cam = model.vertices @ R.T
        cam[:, 2] -= self.distance                 # camera at origin, model along -z

        tri = cam[model.faces]                      # (M, 3, 3)
        depth = -tri[:, :, 2]                       # distance from camera (positive = in front)

        valid = (depth > config.NEAR_PLANE).all(axis=1)

        # Face normals in camera space
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)

        # Back-face culling: only for closed shapes, and only when viewed from outside
        cull = getattr(model, "cull", False) and not self.inside
        if cull:
            valid &= ((n * tri[:, 0]).sum(axis=1) < 0)

        if not valid.any():
            return img
        idx = np.nonzero(valid)[0]
        tri = tri[idx]
        depth = depth[idx]
        n = n[idx]

        # Painter's algorithm: far triangles first, near ones last
        order = np.argsort(-depth.mean(axis=1))
        idx, tri, depth, n = idx[order], tri[order], depth[order], n[order]

        # Perspective projection
        sx = self.cx + tri[:, :, 0] * self.f / depth
        sy = self.cy - tri[:, :, 1] * self.f / depth
        pts = np.clip(np.stack([sx, sy], axis=2), -20000, 20000).astype(np.int32)

        # Shading
        d = n @ self.light
        lit = np.clip(d, 0, 1) if cull else np.abs(d)
        shade = 0.30 + 0.70 * lit
        base = model.colors[idx][:, ::-1].astype(np.float32)     # RGB -> BGR
        colors = np.clip(base * shade[:, None], 0, 255).astype(np.uint8).tolist()

        for p, c in zip(pts, colors):
            cv2.fillConvexPoly(img, p, c)

        return img

    def draw_info(self, img, model):
        txt = f"{model.name} | zoom {self.zoom:.2f}x"
        cv2.putText(img, txt, (20, self.h - 50), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 150), 1, cv2.LINE_AA)
        if self.inside:
            cv2.putText(img, "INSIDE VIEW", (20, 100), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 200, 255), 2, cv2.LINE_AA)
        return img
