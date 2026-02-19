"""
Configuration and tunable parameters for CamSubway.

Keyboard shortcuts (in the OpenCV debug window):
  r        → Recalibrate (stand still for 2 seconds)
  1 / 2    → Decrease / Increase lean sensitivity
  3 / 4    → Decrease / Increase crouch sensitivity
  5 / 6    → Decrease / Increase jump sensitivity
  p        → Print current thresholds to console
  q / Esc  → Quit
"""

from dataclasses import dataclass, field


@dataclass
class Config:
    # ── Camera ────────────────────────────────────────────────
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480

    # ── Calibration ───────────────────────────────────────────
    calibration_seconds: float = 2.0  # how long to stand still
    calibration_frames: int = 60      # frames to average during calibration

    # ── Movement thresholds (fraction of frame or relative to calibration) ─
    # Lean: how far the shoulder midpoint must shift horizontally
    # relative to hip midpoint, normalised by shoulder width.
    lean_threshold: float = 0.35

    # Crouch: knee bend angle (degrees) below which a crouch is
    # detected.  Standing ≈ 170-180°, crouching ≈ 90-130°.
    # Lower value = need deeper knee bend to trigger.
    crouch_threshold: float = 140.0

    # Jump: wrist Y must be above nose Y by at least this fraction
    # of the calibrated torso height.
    jump_threshold: float = 0.15

    # ── Sensitivity step (how much ± keys adjust thresholds) ──
    sensitivity_step: float = 0.02

    # ── Debounce ──────────────────────────────────────────────
    # Minimum milliseconds between consecutive key-sends for the
    # same action category.
    debounce_ms: int = 300
    debounce_step: int = 50  # How much 7/8 adjusts debounce (ms)

    # ── Key bindings (arrow keys for browser games) ───────────
    key_left: str = "left"
    key_right: str = "right"
    key_jump: str = "up"
    key_slide: str = "down"

    # ── Display ───────────────────────────────────────────────
    window_name: str = "CamSubway - Debug"
    show_skeleton: bool = True
    show_action_label: bool = True

    # ── MediaPipe Pose ────────────────────────────────────────
    pose_min_detection_confidence: float = 0.5
    pose_min_tracking_confidence: float = 0.5

    def print_thresholds(self) -> None:
        print(
            f"\n── Current Thresholds ──\n"
            f"  Lean   : {self.lean_threshold:.3f}  (higher = need bigger lean to trigger)\n"
            f"  Crouch : {self.crouch_threshold:.1f}°  (lower = need deeper knee bend)\n"
            f"  Jump   : {self.jump_threshold:.3f}  (higher = need hands higher above head)\n"
            f"  Debounce: {self.debounce_ms} ms\n"
            f"\n"
            f"  Press L/C/J to type a new value, or 1-6 for quick adjust\n"
            f"  Press 7/8 to adjust debounce ±{self.debounce_step}ms\n"
        )
