from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from pathlib import Path

from tjm_vision_automation.models import BoundingBox, GroundingCandidate

logger = logging.getLogger(__name__)


class DesktopNameFallback:
    def __init__(self, desktop_dir: Path, enable_listview_fallback: bool = True) -> None:
        self.desktop_dir = desktop_dir
        self.enable_listview_fallback = enable_listview_fallback

    def detect(self, target_label: str, aliases: tuple[str, ...]) -> list[GroundingCandidate]:
        matched_name = self._match_desktop_entry_name(target_label, aliases)
        if not matched_name:
            return []

        logger.info("Desktop name fallback matched entry: %s", matched_name)

        if not self.enable_listview_fallback:
            return []

        bbox = self._find_desktop_item_bbox(matched_name, target_label, aliases)
        if not bbox:
            return []

        return [
            GroundingCandidate(
                bbox=bbox,
                confidence=0.95,
                source="desktop_name",
                label=matched_name,
            )
        ]

    def _match_desktop_entry_name(self, target_label: str, aliases: tuple[str, ...]) -> str | None:
        if not self.desktop_dir.exists():
            return None

        names: list[str] = []
        for path in self.desktop_dir.iterdir():
            if path.name.lower().endswith(".ini"):
                continue
            names.append(path.stem)

        if not names:
            return None

        needles = [target_label, *aliases]
        best_name = None
        best_score = 0.0

        for name in names:
            for needle in needles:
                score = _name_score(name, needle)
                if score > best_score:
                    best_score = score
                    best_name = name

        if best_score < 0.7:
            return None
        return best_name

    def _find_desktop_item_bbox(
        self,
        matched_name: str,
        target_label: str,
        aliases: tuple[str, ...],
    ) -> BoundingBox | None:
        try:
            from pywinauto import Desktop
        except Exception as exc:  # noqa: BLE001
            logger.warning("ListView fallback unavailable (pywinauto import failed): %s", exc)
            return None

        match_terms = [matched_name, target_label, *aliases]

        for backend in ("win32", "uia"):
            try:
                desktop = Desktop(backend=backend)
                list_views = desktop.windows(class_name="SysListView32")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed enumerating desktop list view (%s): %s", backend, exc)
                continue

            for list_view in list_views:
                try:
                    wrapper = list_view.wrapper_object()
                    items = wrapper.items()
                except Exception:
                    continue

                best: tuple[float, BoundingBox] | None = None
                for item in items:
                    try:
                        text = item.text()
                        rect = item.rectangle()
                    except Exception:
                        continue

                    score = max(_name_score(text, term) for term in match_terms)
                    if score < 0.7:
                        continue

                    bbox = BoundingBox(left=int(rect.left), top=int(rect.top), right=int(rect.right), bottom=int(rect.bottom))
                    if best is None or score > best[0]:
                        best = (score, bbox)

                if best is not None:
                    return best[1]

        logger.warning("Desktop ListView fallback could not resolve coordinates for '%s'", matched_name)
        return None


def _normalize(value: str) -> str:
    lowered = value.strip().lower()
    lowered = lowered.replace(".lnk", "").replace(".url", "")
    return re.sub(r"[^a-z0-9]+", "", lowered)


def _name_score(a: str, b: str) -> float:
    aa = _normalize(a)
    bb = _normalize(b)
    if not aa or not bb:
        return 0.0
    if aa == bb:
        return 1.0
    if aa in bb or bb in aa:
        return 0.86
    return SequenceMatcher(None, aa, bb).ratio()
