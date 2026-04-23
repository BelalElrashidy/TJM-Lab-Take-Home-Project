from __future__ import annotations

import logging
from tjm_vision_automation.models import GroundingCandidate

logger = logging.getLogger(__name__)


class OpenVocabularyGrounder:
    """Legacy placeholder intentionally disabled in baseline local runtime."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    def detect(self, screenshot_rgb, target_label: str) -> list[GroundingCandidate]:
        logger.info("OpenVocabularyGrounder is disabled in this baseline runtime")
        return []
