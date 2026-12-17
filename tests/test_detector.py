"""Offline unit tests for StationaryMotionDetector."""
from __future__ import annotations

import cv2
import numpy as np
from src.detector import (
    PreviewMotionTracker,
    StationaryMotionDetector,
    draw_incident_boxes,
    merge_bounding_boxes,
)
from src.models import BoundingBox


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
        max_lighting_jump=40.0,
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
        min_contour_area_ratio=0.01,
    )
    detector.check_frame(make_calm_frame(60))

    # Tiny 6x6 speckle (~0.05% of frame) should be filtered below min_contour_area_ratio.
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


def test_multiframe_stabilization_and_roi_masking() -> None:
    """Verify stability_frames waits for calm frames and ROI ignores outside motion."""
    detector = StationaryMotionDetector(
        area_threshold=0.025,
        pixel_diff_threshold=25,
        confirm_frames=2,
        stability_frames=3,
        roi=(0.5, 0.0, 1.0, 1.0),
    )
    r1 = detector.check_frame(make_calm_frame(60))
    r2 = detector.check_frame(make_calm_frame(60))
    r3 = detector.check_frame(make_calm_frame(60))
    assert r1.baseline_locked is False
    assert r2.baseline_locked is False
    assert r3.baseline_locked is True

    # Motion exclusively in left half (outside ROI) must be ignored.
    left_motion = make_calm_frame(60)
    cv2.rectangle(left_motion, (10, 20), (120, 200), (240, 240, 240), thickness=-1)
    for _ in range(3):
        out_res = detector.check_frame(left_motion)
        assert out_res.triggered is False
        assert out_res.change_ratio == 0.0

    # Motion inside right half (ROI) must trigger and offset box x >= 160.
    right_motion = make_calm_frame(60)
    cv2.rectangle(right_motion, (180, 30), (300, 210), (240, 240, 240), thickness=-1)
    assert detector.check_frame(right_motion).triggered is False
    in_res = detector.check_frame(right_motion)
    assert in_res.triggered is True
    assert len(in_res.bounding_boxes) >= 1
    assert in_res.bounding_boxes[0].x >= 160


def test_calm_ema_absorbs_gradual_drift() -> None:
    """Verify slow calm EMA updates baseline gradually during sustained stillness."""
    detector = StationaryMotionDetector(
        area_threshold=0.025,
        pixel_diff_threshold=25,
        confirm_frames=2,
        baseline_alpha=0.2,
    )
    detector.check_frame(make_calm_frame(60))
    for step in range(1, 20):
        res = detector.check_frame(make_calm_frame(60 + step))
        assert res.triggered is False
    # After gradual drift to 79, jumping to 95 stays well within threshold of adapted baseline.
    final_res = detector.check_frame(make_calm_frame(95))
    assert final_res.triggered is False


def test_merge_bounding_boxes_combines_nearby_and_preserves_distant() -> None:
    """Verify nearby/overlapping boxes merge and distant boxes remain separate, largest-first."""
    boxes = [
        BoundingBox(x=10, y=10, w=20, h=20),
        BoundingBox(x=35, y=15, w=25, h=25),  # within pad=16 on x and overlapping on y
        BoundingBox(x=200, y=120, w=60, h=60),  # distant and larger
    ]
    merged = merge_bounding_boxes(boxes, pad=16)
    assert len(merged) == 2
    assert merged[0] == BoundingBox(x=200, y=120, w=60, h=60)
    assert merged[1] == BoundingBox(x=10, y=10, w=50, h=30)


def test_preview_motion_tracker_detects_motion_and_suppresses_shake_and_blackout() -> None:
    """Verify PreviewMotionTracker tracks moving objects but drops shake (>60%) and blackouts."""
    tracker = PreviewMotionTracker(min_contour_area_ratio=0.01, max_change_ratio=0.60)
    calm = make_calm_frame(70)
    for _ in range(8):
        tracker.detect(calm)

    moving = make_calm_frame(70)
    cv2.rectangle(moving, (90, 60), (210, 180), (235, 235, 235), thickness=-1)
    boxes = tracker.detect(moving)
    assert len(boxes) >= 1
    assert boxes[0].w >= 80
    assert boxes[0].h >= 80

    # Blackout and overexposed frames return empty list.
    assert tracker.detect(np.zeros((240, 320, 3), dtype=np.uint8)) == []
    assert tracker.detect(np.full((240, 320, 3), 255, dtype=np.uint8)) == []

    # Full-frame camera shake (>60% changed pixels) must be suppressed.
    shaken = np.full((240, 320, 3), 210, dtype=np.uint8)
    assert tracker.detect(shaken) == []


def test_draw_incident_boxes_renders_copy_without_mutating_input() -> None:
    """Verify draw_incident_boxes leaves the source frame untouched and draws onto copy."""
    raw = make_calm_frame(60)
    raw_before = raw.copy()
    boxes = [BoundingBox(x=50, y=40, w=100, h=90)]

    annotated = draw_incident_boxes(raw, boxes, risk_level="hoog", label="PERSOON [HOOG]")
    assert np.array_equal(raw, raw_before)
    assert not np.array_equal(annotated, raw)
    assert draw_incident_boxes(raw, [], risk_level="laag").shape == raw.shape
    assert np.array_equal(draw_incident_boxes(raw, [], risk_level="laag"), raw)
