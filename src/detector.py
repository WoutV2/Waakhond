"""Stationary-only illumination-invariant motion detector for Opdracht 4."""
from __future__ import annotations

import threading
import cv2
import numpy as np
from pydantic import BaseModel, Field
from src.models import BoundingBox, RiskLevel

BLACKOUT_MEAN_THRESHOLD = 10.0
OVEREXPOSED_MEAN_THRESHOLD = 248.0

RISK_COLORS_BGR: dict[RiskLevel, tuple[int, int, int]] = {
    "laag": (70, 190, 70),
    "middel": (0, 165, 255),
    "hoog": (45, 55, 230),
}


class MotionCheckResult(BaseModel):
    """Result of comparing one video frame against the stationary baseline."""

    triggered: bool
    change_ratio: float
    consecutive_hits: int
    has_baseline: bool
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)
    baseline_locked: bool = True
    quality_issue: str | None = None


def preprocess_frame(frame: np.ndarray, blur_kernel_size: int = 21) -> np.ndarray:
    """Convert a BGR frame to blurred grayscale to suppress camera sensor noise."""
    kernel = max(3, int(blur_kernel_size))
    if kernel % 2 == 0:
        kernel += 1
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (kernel, kernel), 0)


def compute_frame_sharpness(frame: np.ndarray) -> float:
    """Estimate focus sharpness via Laplacian variance (higher is sharper)."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def parse_roi(roi_str: str) -> tuple[float, float, float, float] | None:
    """Parse normalized ROI string `x1,y1,x2,y2` in [0, 1], or return None."""
    cleaned = roi_str.strip()
    if not cleaned:
        return None
    parts = [part.strip() for part in cleaned.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Invalid MOTION_ROI '{roi_str}': expected 4 comma-separated floats")
    x1, y1, x2, y2 = (float(p) for p in parts)
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(
            f"Invalid MOTION_ROI '{roi_str}': require 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1"
        )
    return (x1, y1, x2, y2)


def _roi_bounds_for_shape(
    height: int,
    width: int,
    roi: tuple[float, float, float, float] | None,
) -> tuple[int, int, int, int]:
    """Convert normalized ROI coordinates into pixel bounds `(x1, y1, x2, y2)`."""
    if roi is None:
        return (0, 0, width, height)
    rx1, ry1, rx2, ry2 = roi
    x1 = max(0, min(width - 1, int(rx1 * width)))
    y1 = max(0, min(height - 1, int(ry1 * height)))
    x2 = max(x1 + 1, min(width, int(rx2 * width)))
    y2 = max(y1 + 1, min(height, int(ry2 * height)))
    return (x1, y1, x2, y2)


def merge_bounding_boxes(boxes: list[BoundingBox], pad: int = 16) -> list[BoundingBox]:
    """Merge overlapping or nearby bounding boxes and return them largest-first."""
    if len(boxes) <= 1:
        return list(boxes)

    current = list(boxes)
    changed = True
    while changed:
        changed = False
        next_boxes: list[BoundingBox] = []
        used = [False] * len(current)

        for idx, box_a in enumerate(current):
            if used[idx]:
                continue
            ax1, ay1 = box_a.x, box_a.y
            ax2, ay2 = box_a.x + box_a.w, box_a.y + box_a.h
            used[idx] = True

            merged_pass = True
            while merged_pass:
                merged_pass = False
                for jdx, box_b in enumerate(current):
                    if used[jdx]:
                        continue
                    bx1, by1 = box_b.x, box_b.y
                    bx2, by2 = box_b.x + box_b.w, box_b.y + box_b.h
                    if (
                        ax1 - pad <= bx2
                        and bx1 - pad <= ax2
                        and ay1 - pad <= by2
                        and by1 - pad <= ay2
                    ):
                        ax1 = min(ax1, bx1)
                        ay1 = min(ay1, by1)
                        ax2 = max(ax2, bx2)
                        ay2 = max(ay2, by2)
                        used[jdx] = True
                        changed = True
                        merged_pass = True

            next_boxes.append(
                BoundingBox(
                    x=ax1,
                    y=ay1,
                    w=max(1, ax2 - ax1),
                    h=max(1, ay2 - ay1),
                )
            )
        current = next_boxes

    current.sort(key=lambda box: box.w * box.h, reverse=True)
    return current


def draw_incident_boxes(
    frame: np.ndarray,
    boxes: list[BoundingBox],
    risk_level: RiskLevel,
    label: str | None = None,
) -> np.ndarray:
    """Draw risk-colored bounding boxes and a pill badge onto a copy of `frame`."""
    annotated = frame.copy()
    if not boxes:
        return annotated

    height, width = annotated.shape[:2]
    color = RISK_COLORS_BGR.get(risk_level, (0, 165, 255))

    for box in boxes:
        x1 = max(0, min(width - 1, box.x))
        y1 = max(0, min(height - 1, box.y))
        x2 = max(x1 + 1, min(width, box.x + box.w))
        y2 = max(y1 + 1, min(height, box.y + box.h))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

    badge_text = label if label is not None else f"RISICO: {risk_level.upper()}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(badge_text, font, font_scale, thickness)
    pill_w = text_w + 12
    pill_h = text_h + baseline + 8

    primary = boxes[0]
    pill_x1 = max(0, min(max(0, width - pill_w), primary.x))
    pill_x2 = min(width, pill_x1 + pill_w)
    if primary.y >= pill_h + 2:
        pill_y2 = primary.y - 2
        pill_y1 = pill_y2 - pill_h
    else:
        pill_y1 = max(0, min(max(0, height - pill_h), primary.y + 2))
        pill_y2 = min(height, pill_y1 + pill_h)

    cv2.rectangle(annotated, (pill_x1, pill_y1), (pill_x2, pill_y2), color, -1)
    text_y = min(height - 2, pill_y2 - baseline - 3)
    cv2.putText(
        annotated,
        badge_text,
        (pill_x1 + 6, text_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return annotated


class StationaryMotionDetector:
    """Thread-safe detector for sustained visual changes while the robot is stationary.

    Features:
    - Frame quality gate (rejects blackouts and overexposed flashes)
    - Multi-frame baseline stabilization (optional via `stability_frames`)
    - Median-shift lighting compensation (resilient to exposure & light flips)
    - Contour-area filtering & bounding boxes (ignores tiny sensor speckles)
    - Calm EMA background adaptation & optional normalized ROI masking
    """

    def __init__(
        self,
        area_threshold: float = 0.025,
        pixel_diff_threshold: int = 25,
        confirm_frames: int = 3,
        blur_kernel_size: int = 21,
        min_contour_area_ratio: float = 0.01,
        baseline_alpha: float = 0.02,
        stability_frames: int = 1,
        stability_threshold: float = 0.015,
        max_lighting_jump: float = 40.0,
        roi: tuple[float, float, float, float] | None = None,
    ) -> None:
        self.area_threshold = area_threshold
        self.pixel_diff_threshold = pixel_diff_threshold
        self.confirm_frames = max(1, confirm_frames)
        self.blur_kernel_size = blur_kernel_size
        self.min_contour_area_ratio = max(0.0, min_contour_area_ratio)
        self.baseline_alpha = max(0.0, min(1.0, baseline_alpha))
        self.stability_frames = max(1, stability_frames)
        self.stability_threshold = max(0.0, stability_threshold)
        self.max_lighting_jump = max(1.0, max_lighting_jump)
        self.roi = roi

        self._lock = threading.Lock()
        self._baseline_float: np.ndarray | None = None
        self._baseline_color: np.ndarray | None = None
        self._last_blurred: np.ndarray | None = None
        self._stability_count: int = 0
        self._consecutive_hits: int = 0
        self._triggered_for_baseline: bool = False
        self._morph_kernel = np.ones((5, 5), dtype=np.uint8)

    def _reset_unlocked(
        self,
        blurred: np.ndarray | None = None,
        color_frame: np.ndarray | None = None,
    ) -> None:
        """Clear or lock the baseline state under `_lock`."""
        if blurred is None:
            self._baseline_float = None
            self._baseline_color = None
            self._last_blurred = None
            self._stability_count = 0
        else:
            self._baseline_float = blurred.astype(np.float32)
            self._baseline_color = color_frame.copy() if color_frame is not None else None
            self._last_blurred = blurred
            self._stability_count = self.stability_frames
        self._consecutive_hits = 0
        self._triggered_for_baseline = False

    def reset(self) -> None:
        """Clear the baseline frame and hit counter (e.g. while the robot moves)."""
        with self._lock:
            self._reset_unlocked(None, None)

    def set_baseline(self, frame: np.ndarray) -> None:
        """Capture a fresh clean baseline frame immediately and reset hit counters."""
        blurred = preprocess_frame(frame, self.blur_kernel_size)
        with self._lock:
            self._reset_unlocked(blurred, frame)

    def has_locked_baseline(self) -> bool:
        """Return True when a stabilized baseline frame is currently active."""
        with self._lock:
            return self._baseline_float is not None

    def get_baseline_color(self) -> np.ndarray | None:
        """Return a copy of the color baseline frame for Before/After VLM analysis."""
        with self._lock:
            return self._baseline_color.copy() if self._baseline_color is not None else None

    def _roi_bounds(self, height: int, width: int) -> tuple[int, int, int, int]:
        """Convert normalized ROI coordinates into pixel bounds `(x1, y1, x2, y2)`."""
        return _roi_bounds_for_shape(height, width, self.roi)

    @staticmethod
    def _check_frame_quality(blurred: np.ndarray) -> str | None:
        """Reject blackout or overexposed frames before motion comparison."""
        mean_luma = float(np.mean(blurred))
        if mean_luma < BLACKOUT_MEAN_THRESHOLD:
            return "blackout"
        if mean_luma > OVEREXPOSED_MEAN_THRESHOLD:
            return "overexposed"
        return None

    def _compare_roi(
        self,
        baseline_u8: np.ndarray,
        blurred: np.ndarray,
    ) -> tuple[float, list[BoundingBox], float]:
        """Compute lighting-compensated change ratio, bounding boxes, and median shift."""
        height, width = blurred.shape[:2]
        x1, y1, x2, y2 = self._roi_bounds(height, width)
        base_roi = baseline_u8[y1:y2, x1:x2]
        curr_roi = blurred[y1:y2, x1:x2]

        signed_diff = curr_roi.astype(np.int16) - base_roi.astype(np.int16)
        median_shift = float(np.median(signed_diff))
        compensated = np.clip(np.abs(signed_diff - median_shift), 0, 255).astype(np.uint8)

        _, thresholded = cv2.threshold(
            compensated,
            self.pixel_diff_threshold,
            255,
            cv2.THRESH_BINARY,
        )
        cleaned = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, self._morph_kernel)
        dilated = cv2.dilate(cleaned, self._morph_kernel, iterations=1)

        roi_area = int(dilated.shape[0] * dilated.shape[1])
        if roi_area <= 0:
            return 0.0, [], median_shift

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_contour_area = self.min_contour_area_ratio * roi_area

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
                        x=x1 + int(bx),
                        y=y1 + int(by),
                        w=max(1, int(bw)),
                        h=max(1, int(bh)),
                    ),
                )
            )

        boxes_with_area.sort(key=lambda item: item[0], reverse=True)
        boxes = merge_bounding_boxes([box for _, box in boxes_with_area])
        changed_pixels = int(cv2.countNonZero(kept_mask))
        change_ratio = min(1.0, changed_pixels / roi_area)
        return change_ratio, boxes, median_shift

    def score_against_baseline(self, frame: np.ndarray) -> tuple[float, list[BoundingBox]]:
        """Read-only comparison against the active baseline without mutating state."""
        blurred = preprocess_frame(frame, self.blur_kernel_size)
        if self._check_frame_quality(blurred) is not None:
            return 0.0, []
        with self._lock:
            if self._baseline_float is None or self._baseline_float.shape != blurred.shape:
                return 0.0, []
            baseline_u8 = np.clip(self._baseline_float, 0, 255).astype(np.uint8)
            change_ratio, boxes, _ = self._compare_roi(baseline_u8, blurred)
            return change_ratio, boxes

    def _step_stabilization_unlocked(
        self,
        blurred: np.ndarray,
        frame: np.ndarray,
    ) -> MotionCheckResult | None:
        """Advance multi-frame stabilization; returns result while stabilizing, else None."""
        if (
            self._baseline_float is not None
            and self._baseline_float.shape == blurred.shape
        ):
            return None

        if self._baseline_float is not None and self._baseline_float.shape != blurred.shape:
            self._reset_unlocked(None, None)

        if self.stability_frames <= 1:
            self._reset_unlocked(blurred, frame)
            return MotionCheckResult(
                triggered=False,
                change_ratio=0.0,
                consecutive_hits=0,
                has_baseline=True,
                baseline_locked=True,
            )

        if self._last_blurred is None or self._last_blurred.shape != blurred.shape:
            self._last_blurred = blurred
            self._stability_count = 1
        else:
            prev_ratio, _, _ = self._compare_roi(self._last_blurred, blurred)
            self._last_blurred = blurred
            if prev_ratio <= self.stability_threshold:
                self._stability_count += 1
            else:
                self._stability_count = 1

        if self._stability_count >= self.stability_frames:
            self._reset_unlocked(blurred, frame)
            return MotionCheckResult(
                triggered=False,
                change_ratio=0.0,
                consecutive_hits=0,
                has_baseline=True,
                baseline_locked=True,
            )

        return MotionCheckResult(
            triggered=False,
            change_ratio=0.0,
            consecutive_hits=0,
            has_baseline=False,
            baseline_locked=False,
        )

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
                    has_baseline=self._baseline_float is not None,
                    baseline_locked=self._baseline_float is not None,
                    quality_issue=quality_issue,
                )

            stabilizing_result = self._step_stabilization_unlocked(blurred, frame)
            if stabilizing_result is not None:
                return stabilizing_result

            assert self._baseline_float is not None
            baseline_u8 = np.clip(self._baseline_float, 0, 255).astype(np.uint8)
            change_ratio, boxes, median_shift = self._compare_roi(baseline_u8, blurred)

            # Large global brightness jump with minimal structural residual: re-sync baseline.
            if abs(median_shift) >= self.max_lighting_jump and change_ratio < self.area_threshold:
                self._baseline_float = blurred.astype(np.float32)
                self._baseline_color = frame.copy()
                self._consecutive_hits = 0
                return MotionCheckResult(
                    triggered=False,
                    change_ratio=change_ratio,
                    consecutive_hits=0,
                    has_baseline=True,
                    bounding_boxes=[],
                    baseline_locked=True,
                    quality_issue="lighting_jump",
                )

            if change_ratio >= self.area_threshold:
                self._consecutive_hits += 1
            else:
                self._consecutive_hits = 0
                if self.baseline_alpha > 0.0:
                    self._baseline_float = (
                        (1.0 - self.baseline_alpha) * self._baseline_float
                        + self.baseline_alpha * blurred.astype(np.float32)
                    )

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
                baseline_locked=True,
            )


class PreviewMotionTracker:
    """Thread-safe visual-only MOG2 motion tracker for live preview overlays.

    Never triggers alerts, incidents, or VLM calls; suppresses blackouts,
    overexposed frames, and full-frame camera shake during patrolling.
    """

    def __init__(
        self,
        roi: tuple[float, float, float, float] | None = None,
        min_contour_area_ratio: float = 0.01,
        max_change_ratio: float = 0.60,
        history: int = 40,
        var_threshold: float = 36.0,
    ) -> None:
        self.roi = roi
        self.min_contour_area_ratio = max(0.0, min_contour_area_ratio)
        self.max_change_ratio = max(0.05, min(1.0, max_change_ratio))
        self.history = max(1, history)
        self.var_threshold = max(1.0, var_threshold)

        self._lock = threading.Lock()
        self._morph_kernel = np.ones((5, 5), dtype=np.uint8)
        self._last_roi_shape: tuple[int, int] | None = None
        self._subtractor = self._new_subtractor()

    def _new_subtractor(self) -> cv2.BackgroundSubtractorMOG2:
        """Create a fresh MOG2 background subtractor instance."""
        return cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.var_threshold,
            detectShadows=False,
        )

    def reset(self) -> None:
        """Reset the MOG2 background model."""
        with self._lock:
            self._subtractor = self._new_subtractor()
            self._last_roi_shape = None

    def detect(self, frame: np.ndarray) -> list[BoundingBox]:
        """Return visual-only motion boxes for `frame`, or `[]` if suppressed."""
        if StationaryMotionDetector._check_frame_quality(preprocess_frame(frame, 5)) is not None:
            return []

        height, width = frame.shape[:2]
        x1, y1, x2, y2 = _roi_bounds_for_shape(height, width, self.roi)
        roi_frame = frame[y1:y2, x1:x2]
        roi_shape = (int(roi_frame.shape[0]), int(roi_frame.shape[1]))
        roi_area = roi_shape[0] * roi_shape[1]
        if roi_area <= 0:
            return []

        with self._lock:
            if self._last_roi_shape != roi_shape:
                self._subtractor = self._new_subtractor()
                self._last_roi_shape = roi_shape
            fg_mask = self._subtractor.apply(roi_frame)

        cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._morph_kernel)
        dilated = cv2.dilate(cleaned, self._morph_kernel, iterations=1)
        changed_pixels = int(cv2.countNonZero(dilated))
        if (changed_pixels / roi_area) > self.max_change_ratio:
            return []

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_contour_area = self.min_contour_area_ratio * roi_area
        boxes: list[BoundingBox] = []
        for contour in contours:
            if float(cv2.contourArea(contour)) < min_contour_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(contour)
            boxes.append(
                BoundingBox(
                    x=x1 + int(bx),
                    y=y1 + int(by),
                    w=max(1, int(bw)),
                    h=max(1, int(bh)),
                )
            )
        return merge_bounding_boxes(boxes)
