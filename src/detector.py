"""Stationary-only frame-difference motion detector for Opdracht 4."""
from __future__ import annotations

import threading
import cv2
import numpy as np
from pydantic import BaseModel


class MotionCheckResult(BaseModel):
    """Result of comparing one video frame against the stationary baseline."""

    triggered: bool
    change_ratio: float
    consecutive_hits: int
    has_baseline: bool


def preprocess_frame(frame: np.ndarray, blur_kernel_size: int = 21) -> np.ndarray:
    """Convert a BGR frame to blurred grayscale to suppress camera sensor noise."""
    kernel = max(3, int(blur_kernel_size))
    if kernel % 2 == 0:
        kernel += 1
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (kernel, kernel), 0)


class StationaryMotionDetector:
    """Thread-safe detector for sustained visual changes while the robot is stationary.

    To avoid false alarms from lighting flicker or single-frame glitches,
    an alert only fires after `confirm_frames` consecutive frames exceed
    `area_threshold`. Each baseline triggers at most once until reset.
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

    def _compute_change_ratio(
        self,
        baseline: np.ndarray,
        blurred: np.ndarray,
    ) -> float:
        """Calculate the fraction of changed pixels between `baseline` and `blurred`."""
        diff = cv2.absdiff(baseline, blurred)
        _, thresholded = cv2.threshold(
            diff,
            self.pixel_diff_threshold,
            255,
            cv2.THRESH_BINARY,
        )
        # Morphological open removes isolated pixel speckles; dilate connects nearby blobs.
        cleaned = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, self._morph_kernel)
        dilated = cv2.dilate(cleaned, self._morph_kernel, iterations=1)

        changed_pixels = int(cv2.countNonZero(dilated))
        total_pixels = int(dilated.shape[0] * dilated.shape[1])
        return (changed_pixels / total_pixels) if total_pixels > 0 else 0.0

    def check_frame(self, frame: np.ndarray) -> MotionCheckResult:
        """Compare `frame` against the baseline and confirm sustained motion."""
        blurred = preprocess_frame(frame, self.blur_kernel_size)
        with self._lock:
            if self._baseline_gray is None or self._baseline_gray.shape != blurred.shape:
                self._reset_unlocked(blurred)
                return MotionCheckResult(
                    triggered=False,
                    change_ratio=0.0,
                    consecutive_hits=0,
                    has_baseline=True,
                )

            change_ratio = self._compute_change_ratio(self._baseline_gray, blurred)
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
            )
