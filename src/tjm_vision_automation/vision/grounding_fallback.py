from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from tjm_vision_automation.models import BoundingBox, GroundingCandidate

logger = logging.getLogger(__name__)


class GridTemplateGrounder:
    """Template matcher that scans the screenshot in square tiles."""

    def __init__(
        self,
        template_path: Path,
        grid_size: tuple[int, int],
        scales: tuple[float, ...],
        template_threshold: float,
    ) -> None:
        self.template_path = template_path
        self.grid_size = grid_size
        self.scales = scales
        self.template_threshold = template_threshold

    def detect(self, screenshot_bgr: np.ndarray, target_label: str) -> list[GroundingCandidate]:
        if not self.template_path.exists():
            logger.warning("Template not found at %s", self.template_path)
            return []

        template = cv2.imread(str(self.template_path), cv2.IMREAD_GRAYSCALE)
        if template is None:
            logger.warning("Template exists but could not be read: %s", self.template_path)
            return []

        gray = cv2.cvtColor(screenshot_bgr, cv2.COLOR_BGR2GRAY)

        found: list[GroundingCandidate] = []
        for scale in self.scales:
            resized = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            th, tw = resized.shape[:2]
            if th < 10 or tw < 10:
                continue
            if th >= gray.shape[0] or tw >= gray.shape[1]:
                continue

            result = cv2.matchTemplate(gray, resized, cv2.TM_CCOEFF_NORMED)
            
            while True:
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                if max_val < self.template_threshold:
                    break
                    
                x = int(max_loc[0])
                y = int(max_loc[1])
                
                found.append(
                    GroundingCandidate(
                        bbox=BoundingBox(left=x, top=y, right=x + tw, bottom=y + th),
                        confidence=float(max_val),
                        source="grid_template",
                        label=f"{target_label}@{scale:.2f}",
                    )
                )
                
                # Mask out this local maximum to find the next one
                mask_x1 = max(0, x - tw // 2)
                mask_y1 = max(0, y - th // 2)
                mask_x2 = min(result.shape[1], x + tw // 2)
                mask_y2 = min(result.shape[0], y + th // 2)
                result[mask_y1:mask_y2, mask_x1:mask_x2] = -1.0

        return self._deduplicate(found)

    @staticmethod
    def _deduplicate(candidates: list[GroundingCandidate]) -> list[GroundingCandidate]:
        unique: list[GroundingCandidate] = []
        for candidate in sorted(candidates, key=lambda c: c.confidence, reverse=True):
            cx, cy = candidate.bbox.center
            if any(abs(cx - ux) < 24 and abs(cy - uy) < 24 for ux, uy in (u.bbox.center for u in unique)):
                continue
            unique.append(candidate)
        return unique
