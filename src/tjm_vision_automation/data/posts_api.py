from __future__ import annotations

import json
import logging
from pathlib import Path

import requests
import urllib3

# Suppress warnings about insecure requests since we are bypassing SSL verification
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from tjm_vision_automation.models import PostRecord

logger = logging.getLogger(__name__)


def fetch_posts(
    api_url: str,
    limit: int,
    timeout_seconds: float,
    fallback_path: Path,
) -> list[PostRecord]:
    # Standard User-Agent to avoid getting blocked by simple bot protection
    # Source - https://stackoverflow.com/a/63038475
    # Posted by PythonIsBae, modified by community. See post 'Timeline' for change history
    # Retrieved 2026-04-23, License - CC BY-SA 4.0

    headers = {'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/86.0.4240.75 Safari/537.36'}

    # Try primary API
    try:
        response = requests.get(api_url, timeout=timeout_seconds, verify=False, headers=headers)
        response.raise_for_status()
        data = response.json()
        payload = data.get("posts", data) if isinstance(data, dict) else data
        return _to_posts(payload, limit)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Primary API unavailable: %s", exc)

    # Try fallback API (dummyjson)
    # try:
    #     logger.info("Attempting fallback to dummyjson.com API")
    #     response = requests.get("https://dummyjson.com/posts", timeout=timeout_seconds, verify=False, headers=headers)
    #     response.raise_for_status()
    #     data = response.json()
    #     payload = data.get("posts", data) if isinstance(data, dict) else data
    #     return _to_posts(payload, limit)
    # except Exception as exc:
    #     logger.warning("Fallback API unavailable, switching to offline data: %s", exc)

    if fallback_path.exists():
        with fallback_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return _to_posts(payload, limit)

    logger.warning("Fallback file missing, generating synthetic posts")
    return [
        PostRecord(
            post_id=index,
            title=f"Offline Post {index}",
            body="No API response was available, this is generated fallback content.",
        )
        for index in range(1, limit + 1)
    ]


def _to_posts(payload: list[dict], limit: int) -> list[PostRecord]:
    posts: list[PostRecord] = []
    for item in payload[:limit]:
        posts.append(
            PostRecord(
                post_id=int(item.get("id", len(posts) + 1)),
                title=str(item.get("title", "")).strip(),
                body=str(item.get("body", "")).strip(),
            )
        )
    return posts
