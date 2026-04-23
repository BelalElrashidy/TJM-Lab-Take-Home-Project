from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pyautogui

from tjm_vision_automation.models import BoundingBox, GroundingCandidate

logger = logging.getLogger(__name__)


def _deduplicate(candidates: list[GroundingCandidate]) -> list[GroundingCandidate]:
    unique: list[GroundingCandidate] = []
    for candidate in sorted(candidates, key=lambda c: c.confidence, reverse=True):
        cx, cy = candidate.bbox.center
        if any(abs(cx - ux) < 24 and abs(cy - uy) < 24 for ux, uy in (u.bbox.center for u in unique)):
            continue
        unique.append(candidate)
    return unique


class MaskTemplateGrounder:
    def __init__(self, template_path: Path, scales: tuple[float, ...], template_threshold: float) -> None:
        self.template_path = template_path
        self.scales = scales
        self.template_threshold = template_threshold

    def detect(self, screenshot_bgr: np.ndarray, target_label: str) -> list[GroundingCandidate]:
        if not self.template_path.exists():
            return []

        # Read unchanged to get alpha channel if it exists
        template_full = cv2.imread(str(self.template_path), cv2.IMREAD_UNCHANGED)
        if template_full is None:
            return []

        # If it has an alpha channel, use it as mask. Otherwise create a mask from grayscale.
        if template_full.shape[-1] == 4:
            template = cv2.cvtColor(template_full, cv2.COLOR_BGRA2BGR)
            template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
            mask = template_full[:, :, 3]
        else:
            template = cv2.cvtColor(template_full, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(template, 1, 255, cv2.THRESH_BINARY)

        gray = cv2.cvtColor(screenshot_bgr, cv2.COLOR_BGR2GRAY)

        found: list[GroundingCandidate] = []
        for scale in self.scales:
            resized_template = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            resized_mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            th, tw = resized_template.shape[:2]
            if th >= gray.shape[0] or tw >= gray.shape[1]:
                continue

            # TM_CCORR_NORMED is supported with mask
            result = cv2.matchTemplate(gray, resized_template, cv2.TM_CCORR_NORMED, mask=resized_mask)

            while True:
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                if max_val < self.template_threshold:
                    break
                x, y = max_loc
                found.append(GroundingCandidate(
                    bbox=BoundingBox(left=x, top=y, right=x + tw, bottom=y + th),
                    confidence=float(max_val),
                    source="mask_template",
                    label=f"{target_label}@{scale:.2f}"
                ))
                mask_y1, mask_y2 = max(0, y - th // 2), min(result.shape[0], y + th // 2)
                mask_x1, mask_x2 = max(0, x - tw // 2), min(result.shape[1], x + tw // 2)
                result[mask_y1:mask_y2, mask_x1:mask_x2] = -1.0

        return _deduplicate(found)


class CannyTemplateGrounder:
    def __init__(self, template_path: Path, scales: tuple[float, ...], template_threshold: float) -> None:
        self.template_path = template_path
        self.scales = scales
        self.template_threshold = template_threshold

    def detect(self, screenshot_bgr: np.ndarray, target_label: str) -> list[GroundingCandidate]:
        if not self.template_path.exists():
            return []

        template = cv2.imread(str(self.template_path), cv2.IMREAD_GRAYSCALE)
        if template is None:
            return []

        gray = cv2.cvtColor(screenshot_bgr, cv2.COLOR_BGR2GRAY)
        edges_screenshot = cv2.Canny(gray, 50, 150)

        found: list[GroundingCandidate] = []
        for scale in self.scales:
            resized_template = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            edges_template = cv2.Canny(resized_template, 50, 150)
            th, tw = edges_template.shape[:2]
            if th >= gray.shape[0] or tw >= gray.shape[1]:
                continue

            result = cv2.matchTemplate(edges_screenshot, edges_template, cv2.TM_CCOEFF_NORMED)

            while True:
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                if max_val < self.template_threshold:
                    break
                x, y = max_loc
                found.append(GroundingCandidate(
                    bbox=BoundingBox(left=x, top=y, right=x + tw, bottom=y + th),
                    confidence=float(max_val),
                    source="canny_template",
                    label=f"{target_label}@{scale:.2f}"
                ))
                mask_y1, mask_y2 = max(0, y - th // 2), min(result.shape[0], y + th // 2)
                mask_x1, mask_x2 = max(0, x - tw // 2), min(result.shape[1], x + tw // 2)
                result[mask_y1:mask_y2, mask_x1:mask_x2] = -1.0

        return _deduplicate(found)


class ORBFeatureGrounder:
    def __init__(self, template_path: Path) -> None:
        self.template_path = template_path

    def detect(self, screenshot_bgr: np.ndarray, target_label: str) -> list[GroundingCandidate]:
        if not self.template_path.exists():
            return []

        template = cv2.imread(str(self.template_path), cv2.IMREAD_GRAYSCALE)
        if template is None:
            return []

        gray = cv2.cvtColor(screenshot_bgr, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create()
        kp1, des1 = orb.detectAndCompute(template, None)
        kp2, des2 = orb.detectAndCompute(gray, None)

        if des1 is None or des2 is None or len(kp1) == 0 or len(kp2) == 0:
            return []

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        # Require a minimum number of matches
        if len(matches) < 4:
            return []

        # Keep top matches
        matches = matches[:min(20, len(matches))]

        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches])
        
        # Calculate bounding box from matching points
        x_min, y_min = np.min(dst_pts, axis=0)
        x_max, y_max = np.max(dst_pts, axis=0)
        
        # Add a bit of padding to the box
        w, h = x_max - x_min, y_max - y_min
        if w < 10 or h < 10:
            w, h = template.shape[1], template.shape[0]

        # Use average distance as inverted confidence
        avg_dist = np.mean([m.distance for m in matches])
        confidence = max(0.0, 1.0 - (avg_dist / 100.0))

        found = [GroundingCandidate(
            bbox=BoundingBox(left=int(x_min), top=int(y_min), right=int(x_min + w), bottom=int(y_min + h)),
            confidence=float(confidence),
            source="orb_feature",
            label=f"{target_label}"
        )]

        return found


class ColorChannelGrounder:
    def __init__(self, template_path: Path, scales: tuple[float, ...], template_threshold: float, channel: int = 0) -> None:
        self.template_path = template_path
        self.scales = scales
        self.template_threshold = template_threshold
        self.channel = channel  # 0 for Blue, 1 for Green, 2 for Red

    def detect(self, screenshot_bgr: np.ndarray, target_label: str) -> list[GroundingCandidate]:
        if not self.template_path.exists():
            return []

        template_bgr = cv2.imread(str(self.template_path), cv2.IMREAD_COLOR)
        if template_bgr is None:
            return []

        template_channel = template_bgr[:, :, self.channel]
        screenshot_channel = screenshot_bgr[:, :, self.channel]

        found: list[GroundingCandidate] = []
        for scale in self.scales:
            resized_template = cv2.resize(template_channel, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            th, tw = resized_template.shape[:2]
            if th >= screenshot_channel.shape[0] or tw >= screenshot_channel.shape[1]:
                continue

            result = cv2.matchTemplate(screenshot_channel, resized_template, cv2.TM_CCOEFF_NORMED)

            while True:
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                if max_val < self.template_threshold:
                    break
                x, y = max_loc
                found.append(GroundingCandidate(
                    bbox=BoundingBox(left=x, top=y, right=x + tw, bottom=y + th),
                    confidence=float(max_val),
                    source="color_channel",
                    label=f"{target_label}@{scale:.2f}"
                ))
                mask_y1, mask_y2 = max(0, y - th // 2), min(result.shape[0], y + th // 2)
                mask_x1, mask_x2 = max(0, x - tw // 2), min(result.shape[1], x + tw // 2)
                result[mask_y1:mask_y2, mask_x1:mask_x2] = -1.0

        return _deduplicate(found)


class PyAutoGUIGrounder:
    def __init__(self, template_path: Path, confidence: float) -> None:
        self.template_path = template_path
        self.confidence = confidence

    def detect(self, screenshot_bgr: np.ndarray, target_label: str) -> list[GroundingCandidate]:
        if not self.template_path.exists():
            return []

        # PyAutoGUI works on screen, but we can also use locate to search within a PIL Image or OpenCV image
        # Wait, PyAutoGUI locate takes an image path and an image to search in
        # We can just let PyAutoGUI take a screenshot or pass the screenshot to it.
        # But we need to use OpenCV since confidence is required.
        # Actually pyautogui.locate(needle, haystack, confidence)
        import pyautogui
        try:
            # We must convert BGR to RGB for pyautogui if passing numpy array
            screenshot_rgb = cv2.cvtColor(screenshot_bgr, cv2.COLOR_BGR2RGB)
            from PIL import Image
            screenshot_pil = Image.fromarray(screenshot_rgb)
            
            box = pyautogui.locate(str(self.template_path), screenshot_pil, confidence=self.confidence)
            if box:
                return [GroundingCandidate(
                    bbox=BoundingBox(left=int(box.left), top=int(box.top), right=int(box.left + box.width), bottom=int(box.top + box.height)),
                    confidence=self.confidence,
                    source="pyautogui",
                    label=target_label
                )]
        except Exception as e:
            logger.error(f"PyAutoGUI locate failed: {e}")
            
        return []

