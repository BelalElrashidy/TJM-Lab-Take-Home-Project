from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BoundingBox:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def center(self) -> tuple[int, int]:
        return ((self.left + self.right) // 2, (self.top + self.bottom) // 2)

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True)
class GroundingCandidate:
    bbox: BoundingBox
    confidence: float
    source: str
    label: str = ""


@dataclass(frozen=True)
class PostRecord:
    post_id: int
    title: str
    body: str


@dataclass(frozen=True)
class GroundingResult:
    point: tuple[int, int]
    candidate: GroundingCandidate
    screenshot_path: Path
    annotated_path: Path | None


@dataclass(frozen=True)
class GroundingDiagnostic:
    label: str
    screenshot_path: Path
    annotated_path: Path | None
    debug_map_path: Path | None
    best_candidate: GroundingCandidate | None
    candidate_count: int
    passed_threshold: bool
