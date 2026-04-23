from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from tjm_vision_automation.config import Settings
from tjm_vision_automation.models import GroundingCandidate, GroundingDiagnostic, GroundingResult
from tjm_vision_automation.runtime.errors import IconNotFoundError
from tjm_vision_automation.vision.desktop_name_fallback import DesktopNameFallback
from tjm_vision_automation.vision.grounding_fallback import GridTemplateGrounder
from tjm_vision_automation.vision.experimental_grounders import (
    MaskTemplateGrounder,
    CannyTemplateGrounder,
    ORBFeatureGrounder,
    ColorChannelGrounder,
    PyAutoGUIGrounder,
)
from tjm_vision_automation.vision.screenshot import annotate_detection, annotate_search_map, capture_desktop
from tjm_vision_automation.vision.windows_metrics import get_desktop_icon_spacing

logger = logging.getLogger(__name__)


class DesktopGrounder:
    def __init__(self, settings: Settings, project_root: Path) -> None:
        self.settings = settings
        self.project_root = project_root
        self.grid_size = get_desktop_icon_spacing()
        self.grid_matcher = GridTemplateGrounder(
            template_path=settings.template_path(project_root),
            grid_size=self.grid_size,
            scales=settings.template_scales,
            template_threshold=settings.template_threshold,
        )
        self.desktop_name_fallback = DesktopNameFallback(
            desktop_dir=Path.home() / "Desktop",
            enable_listview_fallback=settings.enable_listview_fallback,
        )

    def ground_icon(self, label: str) -> GroundingResult:
        screenshot_path, screenshot_bgr, candidates = self._capture_and_detect(label, method="grid_template")

        best = None
        if candidates:
            ranked = sorted(candidates, key=self._rank_score, reverse=True)
            best = ranked[0]

        if not best or best.confidence < self.settings.confidence_threshold:
            logger.info("Basic detection failed or below threshold. Falling back to mask detection for '%s'", label)
            _, _, mask_candidates = self._capture_and_detect(
                label, method="mask", screenshot_path=screenshot_path, screenshot_bgr=screenshot_bgr
            )
            if mask_candidates:
                mask_ranked = sorted(mask_candidates, key=self._rank_score, reverse=True)
                mask_best = mask_ranked[0]
                if not best or mask_best.confidence > best.confidence:
                    candidates = mask_candidates
                    best = mask_best

        if not candidates or not best:
            raise IconNotFoundError(f"No candidates found for target '{label}'.")

        if best.confidence < self.settings.confidence_threshold:
            raise IconNotFoundError(
                f"Best candidate confidence {best.confidence:.3f} below threshold {self.settings.confidence_threshold:.3f}."
            )

        annotated_path = None
        artifacts = self.settings.artifacts_dir(self.project_root)
        if self.settings.evidence_enabled:
            annotated_path = annotate_detection(
                screenshot=screenshot_bgr,
                bbox=best.bbox,
                label=f"{label} ({best.source}:{best.confidence:.2f})",
                artifacts_dir=artifacts,
            )

        logger.info(
            "Grounded %s at %s via %s (confidence=%.3f)",
            label,
            best.bbox.center,
            best.source,
            best.confidence,
        )

        return GroundingResult(
            point=best.bbox.center,
            candidate=best,
            screenshot_path=screenshot_path,
            annotated_path=annotated_path,
        )

    def diagnose_icon(self, label: str, method: str = "grid_template") -> GroundingDiagnostic:
        screenshot_path, screenshot_bgr, candidates = self._capture_and_detect(label, method)

        ranked = sorted(candidates, key=self._rank_score, reverse=True)
        best = ranked[0] if ranked else None
        passed = bool(best and best.confidence >= self.settings.confidence_threshold)

        artifacts = self.settings.artifacts_dir(self.project_root)
        annotated_path = None
        if best is not None:
            annotated_path = annotate_detection(
                screenshot=screenshot_bgr,
                bbox=best.bbox,
                label=f"{label} ({best.source}:{best.confidence:.2f})",
                artifacts_dir=artifacts,
            )

        debug_map_path = annotate_search_map(
            screenshot=screenshot_bgr,
            candidates=ranked,
            best=best,
            grid_size=self.grid_size,
            label=label,
            artifacts_dir=artifacts,
        )

        logger.info(
            "Diagnostic grounding for %s: candidates=%d best=%s",
            label,
            len(ranked),
            f"{best.source}:{best.confidence:.3f}" if best is not None else "none",
        )

        return GroundingDiagnostic(
            label=label,
            screenshot_path=screenshot_path,
            annotated_path=annotated_path,
            debug_map_path=debug_map_path,
            best_candidate=best,
            candidate_count=len(ranked),
            passed_threshold=passed,
        )

    def _capture_and_detect(
        self, label: str, method: str = "grid_template", screenshot_path: Path | None = None, screenshot_bgr: np.ndarray | None = None
    ) -> tuple[Path, np.ndarray, list[GroundingCandidate]]:
        if screenshot_path is None or screenshot_bgr is None:
            artifacts = self.settings.artifacts_dir(self.project_root)
            screenshot_path, screenshot_bgr = capture_desktop(artifacts)

        candidates = []
        if method == "grid_template":
            candidates.extend(self.grid_matcher.detect(screenshot_bgr, label))
        elif method == "mask":
            grounder = MaskTemplateGrounder(self.settings.template_path(self.project_root), self.settings.template_scales, self.settings.template_threshold)
            candidates.extend(grounder.detect(screenshot_bgr, label))
        elif method == "canny":
            grounder = CannyTemplateGrounder(self.settings.template_path(self.project_root), self.settings.template_scales, self.settings.template_threshold)
            candidates.extend(grounder.detect(screenshot_bgr, label))
        elif method == "orb":
            grounder = ORBFeatureGrounder(self.settings.template_path(self.project_root))
            candidates.extend(grounder.detect(screenshot_bgr, label))
        elif method == "color_channel":
            grounder = ColorChannelGrounder(self.settings.template_path(self.project_root), self.settings.template_scales, self.settings.template_threshold, channel=0) # Using Blue channel as default
            candidates.extend(grounder.detect(screenshot_bgr, label))
        elif method == "pyautogui":
            grounder = PyAutoGUIGrounder(self.settings.template_path(self.project_root), self.settings.template_threshold)
            candidates.extend(grounder.detect(screenshot_bgr, label))

        name_candidates = self.desktop_name_fallback.detect(label, self.settings.aliases())

        if candidates and name_candidates:
            from dataclasses import replace
            boosted = []
            for c in candidates:
                min_dist = min(((c.bbox.center[0] - nc.bbox.center[0])**2 + (c.bbox.center[1] - nc.bbox.center[1])**2)**0.5 for nc in name_candidates)
                if min_dist < 120:  # Within ~1 grid cell
                    boosted.append(replace(c, confidence=c.confidence + 0.5, source=c.source + "+verified"))
                else:
                    boosted.append(c)
            candidates = boosted

        if not candidates:
            candidates.extend(name_candidates)

        return screenshot_path, screenshot_bgr, candidates

    def _rank_score(self, candidate: GroundingCandidate) -> float:
        source_weight = {
            "grid_template": 1.0,
            "desktop_name": 0.95,
        }.get(candidate.source, 0.7)

        size = candidate.bbox.width * candidate.bbox.height
        size_bonus = 0.0
        if 1200 <= size <= 22000:
            size_bonus = 0.05
        elif size < 600 or size > 45000:
            size_bonus = -0.08

        return candidate.confidence * source_weight + size_bonus
