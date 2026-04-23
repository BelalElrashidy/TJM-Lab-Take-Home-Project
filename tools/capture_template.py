from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import ImageGrab


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "assets" / "templates" / "notepad_icon.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    image = ImageGrab.grab(all_screens=False)
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    roi = cv2.selectROI("Select Notepad Icon", frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    x, y, w, h = roi
    if w <= 0 or h <= 0:
        print("No template selected.")
        return

    crop = frame[y : y + h, x : x + w]
    cv2.imwrite(str(output), crop)
    print(f"Template saved: {output}")


if __name__ == "__main__":
    main()
