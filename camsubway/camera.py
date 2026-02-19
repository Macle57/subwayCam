"""Webcam capture wrapper using OpenCV."""

from __future__ import annotations

import cv2
import numpy as np

from camsubway.config import Config


class Camera:
    """Thin wrapper around cv2.VideoCapture."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.cap = cv2.VideoCapture(cfg.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera index {cfg.camera_index}. "
                "Check that a webcam is connected."
            )

    def read(self) -> np.ndarray | None:
        """Return a BGR frame, or None on failure."""
        ok, frame = self.cap.read()
        if not ok:
            return None
        # Mirror so movements feel natural (left = left)
        return cv2.flip(frame, 1)

    def release(self) -> None:
        self.cap.release()
