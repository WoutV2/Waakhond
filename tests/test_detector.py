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


def test_global_lighting_shift_produces_zero_false_alarms() -> None:
    """Verify uniform exposure/lighting jumps cancel out via median compensation."""
    detector = StationaryMotionDetector(
        area_threshold=0.025,
        pixel_diff_threshold=25,
        confirm_frames=3,
    )
    # Textured room background so structural features exist before lighting shift.
    base = make_calm_frame(70)
    cv2.rectangle(base, (20, 20), (100, 120), (110, 110, 110), thickness=-1)
    detector.check_frame(base)

    # Global +50 brightness jump across the entire frame (e.g. room light / auto-exposure).
    brightened = np.clip(base.astype(np.int16) + 50, 0, 255).astype(np.uint8)
    for _ in range(5):
        res = detector.check_frame(brightened)
        assert res.triggered is False
        assert res.consecutive_hits == 0


def test_blackout_and_overexposed_frames_do_not_trigger_or_corrupt_baseline() -> None:
    """Verify blackout and blown-out frames are rejected safely."""
    detector = StationaryMotionDetector(confirm_frames=2)
    detector.check_frame(make_calm_frame(80))

    black = np.zeros((240, 320, 3), dtype=np.uint8)
    black_res = detector.check_frame(black)
    assert black_res.triggered is False
    assert black_res.quality_issue == "blackout"
    assert black_res.has_baseline is True

    white = np.full((240, 320, 3), 255, dtype=np.uint8)
    white_res = detector.check_frame(white)
    assert white_res.triggered is False
    assert white_res.quality_issue == "overexposed"

    # Original baseline remains intact and triggers normally when real motion appears.
    assert detector.check_frame(make_motion_frame(80)).triggered is False
    assert detector.check_frame(make_motion_frame(80)).triggered is True


def test_contour_filtering_ignores_speckles_and_returns_bounding_boxes() -> None:
    """Verify tiny noise speckles are ignored while real objects yield bounding boxes."""
    detector = StationaryMotionDetector(
        area_threshold=0.025,
        pixel_diff_threshold=25,
        confirm_frames=2,
    )
    detector.check_frame(make_calm_frame(60))

    # Tiny 6x6 speckle (~0.05% of frame) should be filtered below MIN_CONTOUR_AREA_RATIO.
    speckle = make_calm_frame(60)
    cv2.rectangle(speckle, (10, 10), (16, 16), (250, 250, 250), thickness=-1)
    speckle_res = detector.check_frame(speckle)
    assert speckle_res.change_ratio == 0.0
    assert speckle_res.bounding_boxes == []

    # Real object (~25% area) produces bounding box and triggers after 2 frames.
    res1 = detector.check_frame(make_motion_frame(60))
    res2 = detector.check_frame(make_motion_frame(60))
    assert res1.triggered is False
    assert res2.triggered is True
    assert len(res2.bounding_boxes) >= 1
    assert res2.bounding_boxes[0].w >= 140
    assert res2.bounding_boxes[0].h >= 120


def test_closeup_textured_object_still_triggers() -> None:
    """Verify a large textured foreground object (>60% frame) still triggers cleanly."""
    detector = StationaryMotionDetector(
        area_threshold=0.025,
        pixel_diff_threshold=25,
        confirm_frames=2,
    )
    detector.check_frame(make_calm_frame(60))

    closeup = make_calm_frame(60)
    cv2.rectangle(closeup, (20, 10), (300, 230), (220, 220, 220), thickness=-1)
    cv2.rectangle(closeup, (80, 50), (200, 190), (40, 40, 40), thickness=-1)

    assert detector.check_frame(closeup).triggered is False
    res = detector.check_frame(closeup)
    assert res.triggered is True
    assert res.change_ratio > 0.15
