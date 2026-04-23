from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def retry_with_delay(
    func: Callable[[], T],
    retries: int,
    delay_seconds: float,
    should_retry: Callable[[Exception], bool] | None = None,
) -> T:
    last_error: Exception | None = None
    attempts = max(1, retries)

    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if should_retry is not None and not should_retry(exc):
                raise
            if attempt < attempts:
                time.sleep(delay_seconds)

    assert last_error is not None
    raise last_error
