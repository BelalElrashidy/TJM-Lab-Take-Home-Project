from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageGrab

from tjm_vision_automation.models import BoundingBox, GroundingCandidate


def capture_desktop(artifacts_dir: Path) -> tuple[Path, np.ndarray]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    screenshot_path = artifacts_dir / f"desktop_{timestamp}.png"

    image = ImageGrab.grab(all_screens=False)
    image.save(screenshot_path)

    np_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    return screenshot_path, np_image


def annotate_detection(
    screenshot: np.ndarray,
    bbox: BoundingBox,
    label: str,
    artifacts_dir: Path,
) -> Path:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    annotated_path = artifacts_dir / f"annotated_{timestamp}.png"

    canvas = screenshot.copy()
    cv2.rectangle(
        canvas,
        (bbox.left, bbox.top),
        (bbox.right, bbox.bottom),
        (0, 255, 0),
        2,
    )
    cv2.putText(
        canvas,
        label,
        (bbox.left, max(20, bbox.top - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.imwrite(str(annotated_path), canvas)
    return annotated_path


def annotate_search_map(
    screenshot: np.ndarray,
    candidates: list[GroundingCandidate],
    best: GroundingCandidate | None,
    grid_size: tuple[int, int],
    label: str,
    artifacts_dir: Path,
) -> Path:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    debug_path = artifacts_dir / f"debug_map_{timestamp}.png"

    canvas = screenshot.copy()
    height, width = canvas.shape[:2]
    
    grid_w, grid_h = grid_size

    for x in range(0, width, max(32, grid_w)):
        cv2.line(canvas, (x, 0), (x, height), (70, 70, 70), 1)
    for y in range(0, height, max(32, grid_h)):
        cv2.line(canvas, (0, y), (width, y), (70, 70, 70), 1)

    top_candidates = sorted(candidates, key=lambda c: c.confidence, reverse=True)[:12]
    for idx, candidate in enumerate(top_candidates, start=1):
        color = (0, 165, 255)
        thickness = 1
        if best is not None and candidate == best:
            color = (0, 255, 0)
            thickness = 2

        cv2.rectangle(
            canvas,
            (candidate.bbox.left, candidate.bbox.top),
            (candidate.bbox.right, candidate.bbox.bottom),
            color,
            thickness,
        )
        text = f"{idx}:{candidate.source} {candidate.confidence:.2f}"
        cv2.putText(
            canvas,
            text,
            (candidate.bbox.left, max(20, candidate.bbox.top - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    status = f"target={label} candidates={len(candidates)}"
    cv2.putText(canvas, status, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(debug_path), canvas)
    return debug_path
