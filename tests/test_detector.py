"""Offline unit tests for StationaryMotionDetector."""
from __future__ import annotations

import cv2
import numpy as np
from src.detector import StationaryMotionDetector


def make_calm_frame(brightness: int = 60) -> np.ndarray:
    """Create a uniform gray 240x320 BGR frame."""
    return np.full((240, 320, 3), brightness, dtype=np.uint8)


def make_motion_frame(brightness: int = 60) -> np.ndarray:
    """Create a 240x320 BGR frame with a clear intruder rectangle (~25% area)."""
    frame = make_calm_frame(brightness)
    cv2.rectangle(frame, (80, 50), (240, 190), (235, 235, 235), thickness=-1)
    return frame


def test_calm_and_minor_noise_produce_zero_false_alarms() -> None:
    """Verify minor illumination drift never triggers a false alarm."""
    detector = StationaryMotionDetector(
        area_threshold=0.025,
        pixel_diff_threshold=25,
        confirm_frames=3,
    )
    baseline = make_calm_frame(60)
    first_result = detector.check_frame(baseline)
    assert first_result.triggered is False
    assert first_result.has_baseline is True

    # Small brightness drift (+6) stays well below pixel_diff_threshold (25).
    for offset in (0, 3, -3, 6, -4, 2, 0):
        frame = make_calm_frame(60 + offset)
        result = detector.check_frame(frame)
        assert result.triggered is False
        assert result.consecutive_hits == 0


def test_single_spike_frame_does_not_trigger() -> None:
    """Verify a single transient motion frame resets cleanly without triggering."""
    detector = StationaryMotionDetector(confirm_frames=3)
    detector.check_frame(make_calm_frame())

    spike = detector.check_frame(make_motion_frame())
    assert spike.triggered is False
    assert spike.consecutive_hits == 1

    recovered = detector.check_frame(make_calm_frame())
    assert recovered.triggered is False
    assert recovered.consecutive_hits == 0


def test_sustained_motion_triggers_exactly_once_per_baseline() -> None:
    """Verify sustained motion triggers on the confirmation frame and does not repeat."""
    detector = StationaryMotionDetector(
        area_threshold=0.025,
        pixel_diff_threshold=25,
        confirm_frames=3,
    )
    detector.check_frame(make_calm_frame())

    hit1 = detector.check_frame(make_motion_frame())
    hit2 = detector.check_frame(make_motion_frame())
    hit3 = detector.check_frame(make_motion_frame())
    hit4 = detector.check_frame(make_motion_frame())

    assert hit1.triggered is False
    assert hit2.triggered is False
    assert hit3.triggered is True
    assert hit3.consecutive_hits == 3
    assert hit3.change_ratio > 0.025
    assert hit4.triggered is False


def test_reset_clears_baseline_and_counters() -> None:
    """Verify `reset()` discards prior baseline and hit streak."""
    detector = StationaryMotionDetector(confirm_frames=3)
    detector.check_frame(make_calm_frame())
    detector.check_frame(make_motion_frame())
    detector.check_frame(make_motion_frame())

    detector.reset()
    after_reset = detector.check_frame(make_motion_frame())
    assert after_reset.triggered is False
    assert after_reset.consecutive_hits == 0
    assert after_reset.change_ratio == 0.0
