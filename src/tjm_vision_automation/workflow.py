from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import threading

from tjm_vision_automation.automation.desktop import double_click, reveal_desktop
from tjm_vision_automation.automation.notepad import (
    close_notepad,
    focus_notepad,
    save_document,
    type_post_content,
    wait_for_notepad,
)
from tjm_vision_automation.config import Settings
from tjm_vision_automation.data.posts_api import fetch_posts
from tjm_vision_automation.runtime.errors import IconNotFoundError, NotepadLaunchError
from tjm_vision_automation.runtime.files import resolve_non_conflicting_path
from tjm_vision_automation.runtime.logging_utils import configure_logging
from tjm_vision_automation.runtime.retry import retry_with_delay
from tjm_vision_automation.vision.grounding import DesktopGrounder

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSummary:
    processed: int
    succeeded: int
    failed: int
    stopped: bool = False


def run_workflow(
    settings: Settings,
    project_root: Path,
    progress_callback: Callable[[str, dict[str, object]], None] | None = None,
    stop_event: threading.Event | None = None,
) -> RunSummary:
    artifacts_dir = settings.artifacts_dir(project_root)
    output_dir = settings.output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = configure_logging(artifacts_dir)
    logger.info("Run log: %s", log_path)
    logger.info("Output directory: %s", output_dir)

    posts = fetch_posts(
        api_url=settings.api_url,
        limit=settings.post_limit,
        timeout_seconds=settings.api_timeout_seconds,
        fallback_path=settings.fallback_posts_path(project_root),
    )
    logger.info("Loaded %d posts", len(posts))
    if progress_callback:
        progress_callback("info", {"message": f"Loaded {len(posts)} posts"})

    grounder = DesktopGrounder(settings=settings, project_root=project_root)

    succeeded = 0
    failed = 0
    processed = 0
    stopped = False

    for post in posts:
        if stop_event is not None and stop_event.is_set():
            stopped = True
            logger.info("Stop requested. Ending run before post id=%s", post.post_id)
            break

        processed += 1
        logger.info("Processing post id=%s", post.post_id)
        if progress_callback:
            progress_callback("post_start", {"post_id": post.post_id})
        try:
            def locate_and_launch():
                reveal_desktop(settings.between_actions_delay_seconds)
                result = grounder.ground_icon(settings.target_label)
                double_click(result.point, settings.between_actions_delay_seconds)
                if not wait_for_notepad(settings.launch_timeout_seconds):
                    raise NotepadLaunchError("Notepad did not appear before timeout")
                return result

            detection = retry_with_delay(
                func=locate_and_launch,
                retries=settings.retries,
                delay_seconds=settings.retry_delay_seconds,
                should_retry=lambda exc: isinstance(exc, (IconNotFoundError, NotepadLaunchError)),
            )

            if progress_callback:
                progress_callback(
                    "grounded",
                    {
                        "post_id": post.post_id,
                        "point": detection.point,
                        "source": detection.candidate.source,
                        "confidence": round(detection.candidate.confidence, 4),
                    },
                )

            focus_notepad()
            type_post_content(post, settings.typing_interval_seconds)

            target_path = resolve_non_conflicting_path(output_dir / f"post_{post.post_id}.txt")
            save_document(target_path)
            close_notepad()

            succeeded += 1
            logger.info("Saved post id=%s to %s", post.post_id, target_path)
            if progress_callback:
                progress_callback("saved", {"post_id": post.post_id, "path": str(target_path)})
        except Exception as exc:  # noqa: BLE001
            failed += 1
            logger.exception("Failed post id=%s, continuing: %s", post.post_id, exc)
            if progress_callback:
                progress_callback("error", {"post_id": post.post_id, "error": str(exc)})
            try:
                close_notepad()
            except Exception:
                pass

    summary = RunSummary(processed=processed, succeeded=succeeded, failed=failed, stopped=stopped)
    logger.info("Summary: processed=%d succeeded=%d failed=%d", summary.processed, summary.succeeded, summary.failed)
    if progress_callback:
        progress_callback(
            "summary",
            {
                "processed": summary.processed,
                "succeeded": summary.succeeded,
                "failed": summary.failed,
                "stopped": summary.stopped,
            },
        )
    return summary
