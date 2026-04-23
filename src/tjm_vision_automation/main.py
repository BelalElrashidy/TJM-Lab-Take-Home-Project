from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from tjm_vision_automation.config import Settings
from tjm_vision_automation.ui import run_ui
from tjm_vision_automation.vision.grounding import DesktopGrounder
from tjm_vision_automation.workflow import run_workflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vision-based desktop automation for Notepad")
    parser.add_argument("--target-label", default="Notepad", help="Label to ground on desktop")
    parser.add_argument("--post-limit", type=int, default=10, help="Number of posts to process")
    parser.add_argument("--retries", type=int, default=3, help="Retry attempts for icon grounding/launch")
    parser.add_argument("--retry-delay", type=float, default=1.0, help="Delay between retries in seconds")
    parser.add_argument("--confidence-threshold", type=float, default=0.25, help="Minimum acceptable candidate confidence")
    parser.add_argument("--template-threshold", type=float, default=0.72, help="Template matching threshold")
    parser.add_argument("--template-path", default="", help="Optional path to template image")
    parser.add_argument("--output-dir", default="", help="Optional output directory override")
    parser.add_argument("--ui", action="store_true", help="Launch local UI")
    parser.add_argument("--detect-only", action="store_true", help="Capture and diagnose icon detection only (no clicks/typing)")
    parser.add_argument("--disable-listview-fallback", action="store_true", help="Disable Desktop ListView coordinate fallback")
    parser.add_argument("--no-evidence", action="store_true", help="Disable screenshot annotation artifacts")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    settings = replace(
        Settings(),
        target_label=args.target_label,
        post_limit=max(1, args.post_limit),
        retries=max(1, args.retries),
        retry_delay_seconds=max(0.1, args.retry_delay),
        confidence_threshold=max(0.05, min(0.99, args.confidence_threshold)),
        template_threshold=max(0.5, min(0.99, args.template_threshold)),
        template_path_override=args.template_path.strip() or None,
        output_dir_override=args.output_dir.strip() or None,
        enable_listview_fallback=not args.disable_listview_fallback,
        evidence_enabled=not args.no_evidence,
    )

    project_root = Path(__file__).resolve().parents[2]
    if args.ui:
        return run_ui(project_root=project_root, base_settings=settings)

    if args.detect_only:
        grounder = DesktopGrounder(settings=settings, project_root=project_root)
        diagnostic = grounder.diagnose_icon(settings.target_label)
        print(
            "Detection diagnostic | "
            f"target={diagnostic.label} "
            f"candidates={diagnostic.candidate_count} "
            f"passed={diagnostic.passed_threshold}"
        )
        print(f"screenshot={diagnostic.screenshot_path}")
        print(f"annotated={diagnostic.annotated_path}")
        print(f"search_map={diagnostic.debug_map_path}")
        if diagnostic.best_candidate is not None:
            print(
                "best="
                f"{diagnostic.best_candidate.source} "
                f"confidence={diagnostic.best_candidate.confidence:.3f} "
                f"center={diagnostic.best_candidate.bbox.center}"
            )
        return 0

    summary = run_workflow(settings=settings, project_root=project_root)

    print(
        "Run complete | "
        f"processed={summary.processed} "
        f"succeeded={summary.succeeded} "
        f"failed={summary.failed} "
        f"stopped={summary.stopped}"
    )

    return 0 if summary.succeeded > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
