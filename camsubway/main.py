"""
CamSubway — main loop.

Orchestrates camera → pose → classification → controller,
handles calibration, debug overlay, and keyboard shortcuts.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from camsubway.camera import Camera
from camsubway.classifier import Action, MovementClassifier
from camsubway.config import Config
from camsubway.controller import Controller
from camsubway.pose import PoseDetector


# ── Colours (BGR) ─────────────────────────────────────────────
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

ACTION_COLOURS: dict[Action, tuple[int, int, int]] = {
    Action.LEAN_LEFT: CYAN,
    Action.LEAN_RIGHT: CYAN,
    Action.JUMP: GREEN,
    Action.SLIDE: YELLOW,
    Action.NONE: WHITE,
}

ACTION_LABELS: dict[Action, str] = {
    Action.LEAN_LEFT: "<< LEFT",
    Action.LEAN_RIGHT: "RIGHT >>",
    Action.JUMP: "^^ JUMP ^^",
    Action.SLIDE: "vv SLIDE vv",
    Action.NONE: "---",
}


# ── Threshold editing state ────────────────────────────────
# When the user presses L/C/J, we enter "edit mode" for that
# threshold.  They type digits/dot and press Enter to confirm,
# or Esc to cancel.

EDIT_TARGETS: dict[str, str] = {
    "l": "lean",
    "c": "crouch",
    "j": "jump",
}


def _draw_hud(
    frame: np.ndarray,
    action: Action,
    calibrated: bool,
    sending: bool,
    cfg: Config,
    edit_target: str,
    edit_buffer: str,
) -> None:
    """Draw status text overlay on the debug frame."""
    h, w = frame.shape[:2]

    # ── Action label (large, center-top) ──────────────────────
    label = ACTION_LABELS[action]
    colour = ACTION_COLOURS[action]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.4
    thickness = 3
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    cv2.putText(frame, label, ((w - tw) // 2, 50), font, scale, colour, thickness)

    # ── Bottom bar ────────────────────────────────────────────
    bar_y = h - 12
    status_parts: list[str] = []
    if not calibrated:
        status_parts.append("[NOT CALIBRATED - press R]")
    else:
        status_parts.append("[CALIBRATED]")

    if sending:
        status_parts.append("[SENDING KEYS]")
    else:
        status_parts.append("[PAUSED - Enter to send]")

    status = "  ".join(status_parts)
    cv2.putText(frame, status, (10, bar_y), cv2.FONT_HERSHEY_PLAIN, 1.0, GREEN, 1)

    # ── Threshold info panel (top-right) ──────────────────────
    # Show value + quick explanation of what higher/lower means.
    panel_x = w - 340
    info_lines = [
        (f"[L]ean:   {cfg.lean_threshold:.2f}", "hi=less sensitive"),
        (f"[C]rouch: {cfg.crouch_threshold:.0f} deg", "lo=deeper bend"),
        (f"[J]ump:   {cfg.jump_threshold:.2f}", "hi=less sensitive"),
        (f"Debounce: {cfg.debounce_ms}ms (7-/8+)", ""),
        (f"  1/2 3/4 5/6 = quick +/-", ""),
    ]
    for i, (main_text, hint) in enumerate(info_lines):
        y = 22 + i * 20
        cv2.putText(frame, main_text, (panel_x, y),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, WHITE, 1)
        if hint:
            cv2.putText(frame, hint, (panel_x + 200, y),
                        cv2.FONT_HERSHEY_PLAIN, 0.9, (180, 180, 180), 1)

    # ── Edit-mode overlay ─────────────────────────────────────
    if edit_target:
        overlay_text = f"Set {edit_target} threshold: {edit_buffer}_"
        cv2.putText(frame, overlay_text,
                    (w // 2 - 160, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)
        cv2.putText(frame, "Type a number, Enter=confirm, Esc=cancel",
                    (w // 2 - 190, h // 2 + 30),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, WHITE, 1)


def _calibration_overlay(frame: np.ndarray, progress: float) -> None:
    """Draw a calibration progress bar."""
    h, w = frame.shape[:2]
    cv2.putText(
        frame,
        "CALIBRATING — stand still...",
        (w // 2 - 180, h // 2 - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        YELLOW,
        2,
    )
    bar_x, bar_w, bar_h = 100, w - 200, 30
    bar_y = h // 2
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), WHITE, 2)
    fill = int(bar_w * min(progress, 1.0))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), GREEN, -1)


def run() -> None:  # noqa: C901 — main loop, acceptable complexity
    cfg = Config()
    camera = Camera(cfg)
    detector = PoseDetector(cfg)
    classifier = MovementClassifier(cfg)
    controller = Controller(cfg)

    calibrating = False
    cal_start_time: float = 0.0

    # ── Edit-mode state ───────────────────────────────────────
    edit_target: str = ""    # "lean" / "crouch" / "jump" or empty
    edit_buffer: str = ""    # digits being typed

    print("\n╔════════════════════════════════════════════════════════════╗")
    print("║              CamSubway — Camera Controller                 ║")
    print("╠════════════════════════════════════════════════════════════╣")
    print("║  R          → Recalibrate (stand still 2s)                 ║")
    print("║  Enter      → Toggle key sending ON / OFF                  ║")
    print("║                                                            ║")
    print("║  ── Quick adjust (±0.02 per press) ──                      ║")
    print("║  1 / 2      → Lean  threshold  − / +                      ║")
    print("║  3 / 4      → Crouch threshold − / +                      ║")
    print("║  5 / 6      → Jump  threshold  − / +                      ║")
    print("║  7 / 8      → Debounce delay  − / + (±50ms)               ║")
    print("║                                                            ║")
    print("║  ── Type an exact value ──                                 ║")
    print("║  L          → Edit lean threshold  (type number + Enter)   ║")
    print("║  C          → Edit crouch threshold (type number + Enter)  ║")
    print("║  J          → Edit jump threshold   (type number + Enter)  ║")
    print("║              Esc cancels edit mode                         ║")
    print("║                                                            ║")
    print("║  P          → Print thresholds to console                  ║")
    print("║  Q / Esc    → Quit                                         ║")
    print("╠════════════════════════════════════════════════════════════╣")
    print("║  THRESHOLDS — what do they mean?                           ║")
    print("║  Higher value = LESS sensitive (need bigger movement)       ║")
    print("║  Lower  value = MORE sensitive (triggers on small movement) ║")
    print("║  Lean   : fraction of shoulder-width you must lean          ║")
    print("║  Crouch : knee angle (°) below which crouch triggers        ║")
    print("║           Standing≈170-180°  Crouching≈90-130°             ║")
    print("║  Jump   : how far wrists must rise above nose (× torso)    ║")
    print("╚════════════════════════════════════════════════════════════╝\n")

    # Auto-start calibration
    calibrating = True
    cal_start_time = time.time()
    classifier.calibration.reset()
    print("▶ Auto-calibration started — stand still for "
          f"{cfg.calibration_seconds:.1f}s ...")

    try:
        while True:
            frame = camera.read()
            if frame is None:
                print("Camera read failed. Exiting.")
                break

            landmarks = detector.detect(frame)

            # ── Calibration phase ─────────────────────────────
            if calibrating:
                elapsed = time.time() - cal_start_time
                progress = elapsed / cfg.calibration_seconds

                if landmarks:
                    classifier.calibration.add_frame(landmarks)

                if elapsed >= cfg.calibration_seconds:
                    classifier.calibration.finalise()
                    calibrating = False
                    print("  ✓ Calibration complete! Press Enter to start sending keys.\n")

                # Draw overlay
                if cfg.show_skeleton and landmarks:
                    detector.draw_skeleton(frame)
                _calibration_overlay(frame, progress)
                cv2.imshow(cfg.window_name, frame)
            else:
                # ── Normal loop ───────────────────────────────
                action = Action.NONE
                if landmarks:
                    action = classifier.classify(landmarks)
                    sent = controller.send(action)

                    if cfg.show_skeleton:
                        detector.draw_skeleton(frame)

                _draw_hud(frame, action, classifier.calibration.is_valid,
                          controller.enabled, cfg, edit_target, edit_buffer)
                cv2.imshow(cfg.window_name, frame)

            # ── Handle keyboard input (OpenCV window) ─────────
            key = cv2.waitKey(1) & 0xFF

            # --- Edit-mode input handling ---
            if edit_target:
                if key == 27:  # Esc → cancel edit
                    print(f"  ✗ Cancelled editing {edit_target}")
                    edit_target = ""
                    edit_buffer = ""
                elif key == 13:  # Enter → apply value
                    try:
                        val = float(edit_buffer)
                        if val < 0:
                            raise ValueError
                        if edit_target == "lean":
                            cfg.lean_threshold = val
                        elif edit_target == "crouch":
                            cfg.crouch_threshold = val
                        elif edit_target == "jump":
                            cfg.jump_threshold = val
                        print(f"  ✓ {edit_target} threshold → {val:.3f}")
                    except (ValueError, OverflowError):
                        print(f"  ✗ Invalid number: '{edit_buffer}'")
                    edit_target = ""
                    edit_buffer = ""
                elif key == 8:  # Backspace
                    edit_buffer = edit_buffer[:-1]
                elif chr(key) in "0123456789." if key < 128 else False:
                    edit_buffer += chr(key)
                continue  # skip normal key handling while editing

            # --- Normal key handling ---
            if key == ord("q") or key == 27:  # q or Esc
                break

            elif key == ord("r"):
                # Recalibrate
                calibrating = True
                cal_start_time = time.time()
                classifier.calibration.reset()
                print("▶ Recalibrating — stand still ...")

            elif key == 13:  # Enter
                controller.enabled = not controller.enabled
                state = "ON" if controller.enabled else "OFF"
                print(f"  Key sending: {state}")

            elif key == ord("p"):
                cfg.print_thresholds()

            # ── Enter edit mode for a specific threshold ──────
            elif key == ord("l"):
                edit_target = "lean"
                edit_buffer = ""
                print(f"  ✎ Editing lean threshold (current: {cfg.lean_threshold:.3f})")
                print("    Higher = less sensitive. Type a value + Enter.")
            elif key == ord("c"):
                edit_target = "crouch"
                edit_buffer = ""
                print(f"  ✎ Editing crouch threshold (current: {cfg.crouch_threshold:.1f}°)")
                print("    Knee angle in degrees. 140=mild bend, 110=deep crouch.")
            elif key == ord("j"):
                edit_target = "jump"
                edit_buffer = ""
                print(f"  ✎ Editing jump threshold (current: {cfg.jump_threshold:.3f})")
                print("    Higher = less sensitive. Type a value + Enter.")

            # ── Quick sensitivity adjustments (±step) ─────────
            elif key == ord("1"):
                cfg.lean_threshold = max(0.05, cfg.lean_threshold - cfg.sensitivity_step)
                print(f"  Lean threshold → {cfg.lean_threshold:.3f}")
            elif key == ord("2"):
                cfg.lean_threshold += cfg.sensitivity_step
                print(f"  Lean threshold → {cfg.lean_threshold:.3f}")
            elif key == ord("3"):
                cfg.crouch_threshold = max(60, cfg.crouch_threshold - 5)
                print(f"  Crouch threshold → {cfg.crouch_threshold:.0f}°")
            elif key == ord("4"):
                cfg.crouch_threshold = min(175, cfg.crouch_threshold + 5)
                print(f"  Crouch threshold → {cfg.crouch_threshold:.0f}°")
            elif key == ord("5"):
                cfg.jump_threshold = max(0.0, cfg.jump_threshold - cfg.sensitivity_step)
                print(f"  Jump threshold → {cfg.jump_threshold:.3f}")
            elif key == ord("6"):
                cfg.jump_threshold += cfg.sensitivity_step
                print(f"  Jump threshold → {cfg.jump_threshold:.3f}")
            elif key == ord("7"):
                cfg.debounce_ms = max(50, cfg.debounce_ms - cfg.debounce_step)
                print(f"  Debounce → {cfg.debounce_ms} ms")
            elif key == ord("8"):
                cfg.debounce_ms += cfg.debounce_step
                print(f"  Debounce → {cfg.debounce_ms} ms")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()
        print("Bye!")
