from __future__ import annotations

import time

import pyautogui

pyautogui.FAILSAFE = True


def reveal_desktop(settle_delay: float = 0.4) -> None:
    # Win+M minimizes windows consistently and helps avoid unknown popups occluding icons.
    pyautogui.hotkey("win", "m")
    time.sleep(max(0.1, settle_delay))


def double_click(point: tuple[int, int], settle_delay: float = 0.25) -> None:
    x, y = point
    pyautogui.moveTo(x, y, duration=0.12)
    pyautogui.doubleClick()
    time.sleep(max(0.1, settle_delay))
