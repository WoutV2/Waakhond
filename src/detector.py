"""Stationary-only illumination-invariant motion detector for Opdracht 4."""
from __future__ import annotations

import threading
import cv2
import numpy as np
from pydantic import BaseModel, Field
from src.models import BoundingBox

BLACKOUT_MEAN_THRESHOLD = 10.0
OVEREXPOSED_MEAN_THRESHOLD = 248.0
MIN_CONTOUR_AREA_RATIO = 0.01


class MotionCheckResult(BaseModel):
    """Result of comparing one video frame against the stationary baseline."""

    triggered: bool
    change_ratio: float
    consecutive_hits: int
    has_baseline: bool
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)
    quality_issue: str | None = None


def preprocess_frame(frame: np.ndarray, blur_kernel_size: int = 21) -> np.ndarray:
    """Convert a BGR frame to blurred grayscale to suppress camera sensor noise."""
    kernel = max(3, int(blur_kernel_size))
    if kernel % 2 == 0:
        kernel += 1
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (kernel, kernel), 0)


class StationaryMotionDetector:
    """Thread-safe detector for sustained visual changes while the robot is stationary.

    Features:
    - Frame quality gate (rejects blackouts and overexposed flashes)
    - Median-shift lighting compensation (resilient to exposure & light flips)
    - Morphological cleanup + contour-area filtering & simple bounding boxes
    - Consecutive-frame confirmation (`confirm_frames`, once per baseline)
    """

    def __init__(
        self,
        area_threshold: float = 0.025,
        pixel_diff_threshold: int = 25,
        confirm_frames: int = 3,
        blur_kernel_size: int = 21,
    ) -> None:
        self.area_threshold = area_threshold
        self.pixel_diff_threshold = pixel_diff_threshold
        self.confirm_frames = max(1, confirm_frames)
        self.blur_kernel_size = blur_kernel_size

        self._lock = threading.Lock()
        self._baseline_gray: np.ndarray | None = None
        self._consecutive_hits: int = 0
        self._triggered_for_baseline: bool = False
        self._morph_kernel = np.ones((5, 5), dtype=np.uint8)

    def _reset_unlocked(self, baseline: np.ndarray | None = None) -> None:
        """Update the baseline image and clear streak counters under `_lock`."""
        self._baseline_gray = baseline
        self._consecutive_hits = 0
        self._triggered_for_baseline = False

    def reset(self) -> None:
        """Clear the baseline frame and hit counter (e.g. while the robot moves)."""
        with self._lock:
            self._reset_unlocked(None)

    def set_baseline(self, frame: np.ndarray) -> None:
        """Capture a fresh clean baseline frame and reset hit counters."""
        blurred = preprocess_frame(frame, self.blur_kernel_size)
        with self._lock:
            self._reset_unlocked(blurred)

    @staticmethod
    def _check_frame_quality(blurred: np.ndarray) -> str | None:
        """Reject blackout or overexposed frames before motion comparison."""
        mean_luma = float(np.mean(blurred))
        if mean_luma < BLACKOUT_MEAN_THRESHOLD:
            return "blackout"
        if mean_luma > OVEREXPOSED_MEAN_THRESHOLD:
            return "overexposed"
        return None

    def _compare(
        self,
        baseline: np.ndarray,
        blurred: np.ndarray,
    ) -> tuple[float, list[BoundingBox]]:
        """Compute lighting-compensated change ratio and contour bounding boxes."""
        signed_diff = blurred.astype(np.int16) - baseline.astype(np.int16)
        median_shift = float(np.median(signed_diff))
        compensated = np.clip(np.abs(signed_diff - median_shift), 0, 255).astype(np.uint8)

        _, thresholded = cv2.threshold(
            compensated,
            self.pixel_diff_threshold,
            255,
            cv2.THRESH_BINARY,
        )
        # Morphological open removes isolated pixel speckles; dilate connects nearby blobs.
        cleaned = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, self._morph_kernel)
        dilated = cv2.dilate(cleaned, self._morph_kernel, iterations=1)

        total_pixels = int(dilated.shape[0] * dilated.shape[1])
        if total_pixels <= 0:
            return 0.0, []

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_contour_area = MIN_CONTOUR_AREA_RATIO * total_pixels

        kept_mask = np.zeros_like(dilated)
        boxes_with_area: list[tuple[float, BoundingBox]] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_contour_area:
                continue
            cv2.drawContours(kept_mask, [contour], -1, 255, thickness=-1)
            bx, by, bw, bh = cv2.boundingRect(contour)
            boxes_with_area.append(
                (
                    area,
                    BoundingBox(
                        x=int(bx),
                        y=int(by),
                        w=max(1, int(bw)),
                        h=max(1, int(bh)),
                    ),
                )
            )

        boxes_with_area.sort(key=lambda item: item[0], reverse=True)
        boxes = [box for _, box in boxes_with_area]
        changed_pixels = int(cv2.countNonZero(kept_mask))
        return min(1.0, changed_pixels / total_pixels), boxes

    def check_frame(self, frame: np.ndarray) -> MotionCheckResult:
        """Compare `frame` against the baseline and confirm sustained motion."""
        blurred = preprocess_frame(frame, self.blur_kernel_size)
        quality_issue = self._check_frame_quality(blurred)

        with self._lock:
            if quality_issue is not None:
                self._consecutive_hits = 0
                return MotionCheckResult(
                    triggered=False,
                    change_ratio=0.0,
                    consecutive_hits=0,
                    has_baseline=self._baseline_gray is not None,
                    quality_issue=quality_issue,
                )

            if self._baseline_gray is None or self._baseline_gray.shape != blurred.shape:
                self._reset_unlocked(blurred)
                return MotionCheckResult(
                    triggered=False,
                    change_ratio=0.0,
                    consecutive_hits=0,
                    has_baseline=True,
                )

            change_ratio, boxes = self._compare(self._baseline_gray, blurred)
            if change_ratio >= self.area_threshold:
                self._consecutive_hits += 1
            else:
                self._consecutive_hits = 0

            should_trigger = (
                self._consecutive_hits >= self.confirm_frames
                and not self._triggered_for_baseline
            )
            if should_trigger:
                self._triggered_for_baseline = True

            return MotionCheckResult(
                triggered=should_trigger,
                change_ratio=change_ratio,
                consecutive_hits=self._consecutive_hits,
                has_baseline=True,
                bounding_boxes=boxes,
            )
