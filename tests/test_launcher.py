"""Tests for launcher patrol flags and dashboard alignment."""
from __future__ import annotations

import dashboard
import watchdog_app
from src.launcher import PATROL_FLAGS


def test_every_dashboard_patrol_label_has_launcher_flags() -> None:
    assert set(dashboard.PATROL_LABELS).issubset(set(PATROL_FLAGS))


def test_patrol_flags_parse_and_build_expected_overrides() -> None:
    expected = {
        "straight": {"patrol_mode": "straight"},
        "stationary": {"stationary_only": True},
        "circle": {"patrol_mode": "circle"},
    }
    for patrol, expected_overrides in expected.items():
        args = watchdog_app.parse_args(PATROL_FLAGS[patrol])
        assert watchdog_app.build_cli_overrides(args) == expected_overrides
