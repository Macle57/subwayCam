"""Send keyboard events to the OS (focused window) with debouncing."""

from __future__ import annotations

import time

import pyautogui

from camsubway.classifier import Action
from camsubway.config import Config

# Prevent pyautogui from throwing on edge-of-screen mouse moves
pyautogui.FAILSAFE = False


class Controller:
    """Maps Actions to keyboard presses with per-action debounce."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._last_send: dict[Action, float] = {}
        self._action_key_map: dict[Action, str] = {
            Action.LEAN_LEFT: cfg.key_left,
            Action.LEAN_RIGHT: cfg.key_right,
            Action.JUMP: cfg.key_jump,
            Action.SLIDE: cfg.key_slide,
        }
        self.enabled: bool = False  # toggled by user via Enter key

    def send(self, action: Action) -> bool:
        """Press the key for *action* if debounce allows it.

        Returns True if a key was actually sent.
        """
        if not self.enabled:
            return False
        if action is Action.NONE:
            return False

        now = time.time() * 1000  # ms
        last = self._last_send.get(action, 0)

        if now - last < self.cfg.debounce_ms:
            return False

        key = self._action_key_map.get(action)
        if key is None:
            return False

        pyautogui.press(key)
        self._last_send[action] = now
        return True
