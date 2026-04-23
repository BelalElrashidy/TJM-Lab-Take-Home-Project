from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    target_label: str = "Notepad"
    target_aliases: tuple[str, ...] = ("notepad", "notepad++")
    retries: int = 3
    retry_delay_seconds: float = 1.0
    launch_timeout_seconds: float = 8.0
    output_subdir_name: str = "tjm-project"
    output_dir_override: str | None = None
    typing_interval_seconds: float = 0.002
    between_actions_delay_seconds: float = 0.2
    api_url: str = "http://jsonplaceholder.typicode.com/posts"
    api_timeout_seconds: float = 8.0
    post_limit: int = 10
    confidence_threshold: float = 0.25
    template_threshold: float = 0.72
    template_scales: tuple[float, ...] = (0.5, 0.66, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0)
    template_path_override: str | None = None
    enable_listview_fallback: bool = True
    evidence_enabled: bool = True

    def output_dir(self) -> Path:
        if self.output_dir_override:
            return Path(self.output_dir_override).expanduser()
        desktop = Path.home() / "Desktop"
        return desktop / self.output_subdir_name

    def desktop_output_dir(self) -> Path:
        return self.output_dir()

    def artifacts_dir(self, root: Path) -> Path:
        return root / "evidence"

    def template_path(self, root: Path) -> Path:
        if self.template_path_override:
            return Path(self.template_path_override).expanduser()
        return root / "assets" / "templates" / "notepad_icon.png"

    def fallback_posts_path(self, root: Path) -> Path:
        return root / "src" / "tjm_vision_automation" / "data" / "posts_fallback.json"

    def aliases(self) -> tuple[str, ...]:
        values = [self.target_label, *self.target_aliases]
        normalized: list[str] = []
        seen: set[str] = set()
        for value in values:
            key = value.strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            normalized.append(value.strip())
        return tuple(normalized)
