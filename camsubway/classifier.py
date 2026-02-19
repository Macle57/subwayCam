"""
Classify body landmarks into discrete game actions.

Actions:
  LEAN_LEFT, LEAN_RIGHT, JUMP, SLIDE, NONE
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np

from camsubway.config import Config
from camsubway.pose import BodyLandmarks


class Action(Enum):
    NONE = auto()
    LEAN_LEFT = auto()
    LEAN_RIGHT = auto()
    JUMP = auto()
    SLIDE = auto()


@dataclass
class CalibrationData:
    """Stores the neutral-stance reference values."""

    shoulder_hip_x_offset: float = 0.0   # shoulder_mid.x − hip_mid.x
    torso_height: float = 0.0            # shoulder↔hip vertical distance
    shoulder_width: float = 0.0

    # Rolling accumulators used during calibration
    _frames: list[BodyLandmarks] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.torso_height > 0 and self.shoulder_width > 0

    def reset(self) -> None:
        self._frames.clear()

    def add_frame(self, lm: BodyLandmarks) -> None:
        self._frames.append(lm)

    def finalise(self) -> None:
        """Compute averages from accumulated frames."""
        if not self._frames:
            return
        offsets = [f.shoulder_mid[0] - f.hip_mid[0] for f in self._frames]
        heights = [f.torso_height for f in self._frames]
        widths = [f.shoulder_width for f in self._frames]

        self.shoulder_hip_x_offset = float(np.mean(offsets))
        self.torso_height = float(np.mean(heights))
        self.shoulder_width = float(np.mean(widths))
        self._frames.clear()

        print(
            f"  ✓ Calibrated — torso_h={self.torso_height:.4f}  "
            f"shoulder_w={self.shoulder_width:.4f}  "
            f"x_offset={self.shoulder_hip_x_offset:.4f}"
        )


class MovementClassifier:
    """Decide which Action is happening based on landmarks + calibration."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.calibration = CalibrationData()

    def classify(self, lm: BodyLandmarks) -> Action:
        """Return the dominant action, or Action.NONE."""
        if not self.calibration.is_valid:
            return Action.NONE

        cal = self.calibration
        cfg = self.cfg

        # ── Jump: both wrists above nose ─────────────────────
        wrist_avg_y = (lm.left_wrist[1] + lm.right_wrist[1]) / 2
        nose_y = lm.nose[1]
        jump_margin = cfg.jump_threshold * cal.torso_height
        if wrist_avg_y < nose_y - jump_margin:
            return Action.JUMP

        # ── Crouch: knee bend angle drops below threshold ──────
        # Standing ≈ 170-180°, crouching ≈ 90-130°.
        if lm.avg_knee_angle < cfg.crouch_threshold:
            return Action.SLIDE

        # ── Lean left / right ─────────────────────────────────
        # Horizontal offset of shoulder midpoint relative to hip midpoint,
        # normalised by shoulder width so it's body-size-independent.
        raw_offset = lm.shoulder_mid[0] - lm.hip_mid[0]
        normalised = (raw_offset - cal.shoulder_hip_x_offset)
        if cal.shoulder_width > 0:
            normalised /= cal.shoulder_width

        if normalised < -cfg.lean_threshold:
            return Action.LEAN_LEFT
        if normalised > cfg.lean_threshold:
            return Action.LEAN_RIGHT

        return Action.NONE
