"""Pytest configuration and shared offline test helpers for Waakhond."""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
import pytest

WAAKHOND_ROOT = Path(__file__).resolve().parents[1]
if str(WAAKHOND_ROOT) not in sys.path:
    sys.path.append(str(WAAKHOND_ROOT))


def _noop_sleep(seconds: float) -> None:
    """Ignore sleep requests during fast offline retry and reconnect tests."""
    del seconds


@pytest.fixture
def noop_sleep() -> Callable[[float], None]:
    """Provide a shared no-op sleep callback for retry and reconnect tests."""
    return _noop_sleep
