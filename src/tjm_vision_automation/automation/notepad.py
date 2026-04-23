from __future__ import annotations

import time
from pathlib import Path

import pyautogui
import pygetwindow as gw

from tjm_vision_automation.models import PostRecord

pyautogui.FAILSAFE = True


def wait_for_notepad(timeout_seconds: float) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        windows = gw.getWindowsWithTitle("Notepad")
        if windows:
            return True
        time.sleep(0.2)
    return False


def focus_notepad() -> None:
    windows = gw.getWindowsWithTitle("Notepad")
    if windows:
        try:
            windows[0].activate()
            time.sleep(0.2)
        except Exception:
            pass


import pyperclip

def type_post_content(post: PostRecord, typing_interval_seconds: float = 0.002) -> None:
    content = f"Title: {post.title}\n\n{post.body}"
    pyperclip.copy(content)
    time.sleep(0.1)
    pyautogui.hotkey("ctrl", "a")
    time.sleep(0.1)
    pyautogui.hotkey("ctrl", "v")
    time.sleep(0.3)


def save_document(file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Open Save As dialog
    pyautogui.hotkey("ctrl", "shift", "s")
    time.sleep(1.5)  # Wait generously for the dialog to appear

    # Paste the file path directly into the focused 'File name' box
    pyperclip.copy(str(file_path))
    pyautogui.hotkey("ctrl", "v")
    time.sleep(0.5)
    
    # Press enter to save
    pyautogui.press("enter")
    time.sleep(0.7)


def close_notepad() -> None:
    focus_notepad()
    pyautogui.hotkey("alt", "f4")
    time.sleep(0.5)
    windows = gw.getWindowsWithTitle("Notepad")
    if windows:
        try:
            windows[0].activate()
            time.sleep(0.2)
            pyautogui.hotkey('alt', 'f4')
        except Exception:
            pass

    # If Notepad is still open, it means saving failed or it was modified externally.
    # We remove the 'n' and 'alt+n' key presses to avoid accidentally typing 'n' into text.
    # It will remain open, but the next loop will re-focus it and replace content cleanly 
    # (since we use ctrl+a or just overwrite it) or we could taskkill it.
    # For now, simply log or pass to prevent stray characters.
    pass

