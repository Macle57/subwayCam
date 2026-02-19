"""MediaPipe Pose detection and landmark extraction (Tasks API)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from camsubway.config import Config

# ── MediaPipe Tasks aliases ───────────────────────────────────
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarksConnections = mp.tasks.vision.PoseLandmarksConnections
RunningMode = mp.tasks.vision.RunningMode
PoseLandmark = mp.tasks.vision.PoseLandmark

# Resolve model path relative to this package (or project root)
_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
_MODEL_PATH = _MODEL_DIR / "pose_landmarker_lite.task"


@dataclass
class BodyLandmarks:
    """Key body points normalised to frame dimensions (0‒1)."""

    nose: tuple[float, float]             # (x, y)
    left_shoulder: tuple[float, float]
    right_shoulder: tuple[float, float]
    left_hip: tuple[float, float]
    right_hip: tuple[float, float]
    left_wrist: tuple[float, float]
    right_wrist: tuple[float, float]
    left_knee: tuple[float, float]
    right_knee: tuple[float, float]
    left_ankle: tuple[float, float]
    right_ankle: tuple[float, float]

    # ── Derived helpers ───────────────────────────────────────
    @property
    def shoulder_mid(self) -> tuple[float, float]:
        return (
            (self.left_shoulder[0] + self.right_shoulder[0]) / 2,
            (self.left_shoulder[1] + self.right_shoulder[1]) / 2,
        )

    @property
    def hip_mid(self) -> tuple[float, float]:
        return (
            (self.left_hip[0] + self.right_hip[0]) / 2,
            (self.left_hip[1] + self.right_hip[1]) / 2,
        )

    @property
    def shoulder_width(self) -> float:
        return abs(self.left_shoulder[0] - self.right_shoulder[0])

    @property
    def torso_height(self) -> float:
        """Vertical distance from shoulder midpoint to hip midpoint."""
        return abs(self.shoulder_mid[1] - self.hip_mid[1])

    @staticmethod
    def _angle(a: tuple[float, float], b: tuple[float, float],
               c: tuple[float, float]) -> float:
        """Angle at point *b* formed by segments a→b→c, in degrees."""
        import math
        ba = (a[0] - b[0], a[1] - b[1])
        bc = (c[0] - b[0], c[1] - b[1])
        dot = ba[0] * bc[0] + ba[1] * bc[1]
        mag_ba = math.hypot(*ba)
        mag_bc = math.hypot(*bc)
        if mag_ba == 0 or mag_bc == 0:
            return 180.0
        cos_angle = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
        return math.degrees(math.acos(cos_angle))

    @property
    def left_knee_angle(self) -> float:
        """Angle at left knee (hip→knee→ankle). 180° = straight."""
        return self._angle(self.left_hip, self.left_knee, self.left_ankle)

    @property
    def right_knee_angle(self) -> float:
        """Angle at right knee (hip→knee→ankle). 180° = straight."""
        return self._angle(self.right_hip, self.right_knee, self.right_ankle)

    @property
    def avg_knee_angle(self) -> float:
        """Average of both knee angles."""
        return (self.left_knee_angle + self.right_knee_angle) / 2


class PoseDetector:
    """Wraps MediaPipe PoseLandmarker (Tasks API) to extract landmarks."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

        if not _MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Pose model not found at {_MODEL_PATH}. "
                "Run the download step from the README."
            )

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(_MODEL_PATH)),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=cfg.pose_min_detection_confidence,
            min_pose_presence_confidence=cfg.pose_min_tracking_confidence,
            min_tracking_confidence=cfg.pose_min_tracking_confidence,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._last_result = None  # cache for skeleton drawing

    def detect(self, frame: np.ndarray) -> Optional[BodyLandmarks]:
        """Run pose estimation on a BGR frame.  Returns None if no person."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        self._last_result = result

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return None

        lm = result.pose_landmarks[0]  # first person

        def pt(index: int) -> tuple[float, float]:
            return (lm[index].x, lm[index].y)

        return BodyLandmarks(
            nose=pt(PoseLandmark.NOSE),
            left_shoulder=pt(PoseLandmark.LEFT_SHOULDER),
            right_shoulder=pt(PoseLandmark.RIGHT_SHOULDER),
            left_hip=pt(PoseLandmark.LEFT_HIP),
            right_hip=pt(PoseLandmark.RIGHT_HIP),
            left_wrist=pt(PoseLandmark.LEFT_WRIST),
            right_wrist=pt(PoseLandmark.RIGHT_WRIST),
            left_knee=pt(PoseLandmark.LEFT_KNEE),
            right_knee=pt(PoseLandmark.RIGHT_KNEE),
            left_ankle=pt(PoseLandmark.LEFT_ANKLE),
            right_ankle=pt(PoseLandmark.RIGHT_ANKLE),
        )

    def draw_skeleton(self, frame: np.ndarray) -> None:
        """Draw the last-detected skeleton on *frame* in-place."""
        result = self._last_result
        if result is None or not result.pose_landmarks:
            return

        h, w = frame.shape[:2]
        landmarks = result.pose_landmarks[0]

        # Draw connections
        connections = PoseLandmarksConnections.POSE_LANDMARKS
        for connection in connections:
            start = landmarks[connection.start]
            end = landmarks[connection.end]
            start_pt = (int(start.x * w), int(start.y * h))
            end_pt = (int(end.x * w), int(end.y * h))
            cv2.line(frame, start_pt, end_pt, (0, 255, 0), 2)

        # Draw landmark points
        for landmark in landmarks:
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    def close(self) -> None:
        self._landmarker.close()
