"""Camera stream wrapper supporting laptop webcams, ESP32-S3 MJPEG, and synthetic frames."""
from __future__ import annotations

import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Protocol
import cv2
import numpy as np
from src.config import WatchdogConfig

CLOCKWISE_ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


class VideoCaptureLike(Protocol):
    """Minimal capture interface satisfied by `cv2.VideoCapture` and test doubles."""

    def isOpened(self) -> bool:
        """Return True when the capture stream is currently open."""

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read the next frame as `(ok, frame)`."""

    def release(self) -> None:
        """Release the underlying capture device or stream."""


def parse_camera_source(raw_source: str | int) -> int | str:
    """Convert numeric string sources like '0' into integer webcam indices."""
    if isinstance(raw_source, int):
        return raw_source
    cleaned = raw_source.strip()
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned


def open_cv2_capture(source: int | str) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture, preferring DirectShow on Windows webcams."""
    if isinstance(source, int) and os.name == "nt":
        capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return capture
        capture.release()
    capture = cv2.VideoCapture(source)
    if capture.isOpened():
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def _safe_release_capture(
    capture: VideoCaptureLike | None,
    source: int | str,
) -> None:
    """Release a capture handle safely, logging any unexpected release errors."""
    if capture is None:
        return
    try:
        capture.release()
    except Exception as error:
        print(f"[CAMERA] Warning while releasing source {source}: {error}")


class BaseCamera(ABC):
    """Abstract camera interface for live streams and deterministic tests."""

    @abstractmethod
    def read_frame(self) -> np.ndarray | None:
        """Read the next BGR frame, or None if temporarily unavailable."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True when the camera stream is currently healthy."""

    @abstractmethod
    def status(self) -> str:
        """Return a short human-readable camera status string."""

    @abstractmethod
    def close(self) -> None:
        """Release camera resources cleanly."""

    def flush_buffer(self, max_frames: int = 4) -> None:
        """Discard stale buffered frames before capturing a stationary baseline."""
        del max_frames


class CameraStream(BaseCamera):
    """OpenCV VideoCapture wrapper with bounded backoff auto-reconnect."""

    def __init__(
        self,
        source: int | str = 0,
        capture_factory: Callable[[int | str], VideoCaptureLike] = open_cv2_capture,
        reconnect_delays: tuple[float, ...] = (1.0, 2.0, 5.0),
        sleep_func: Callable[[float], None] = time.sleep,
        rotate: int = 0,
    ) -> None:
        self.source = parse_camera_source(source)
        self._rotation = CLOCKWISE_ROTATIONS.get(rotate)
        self._capture_factory = capture_factory
        self._reconnect_delays = reconnect_delays or (1.0,)
        self._sleep_func = sleep_func
        self._capture: VideoCaptureLike | None = None
        self._status = "initializing"
        self._backoff_index = 0
        self._closed = False
        self._lock = threading.Lock()

    def _release_capture(self) -> None:
        """Release and clear the active capture handle if present."""
        _safe_release_capture(self._capture, self.source)
        self._capture = None

    def _open_capture(self) -> bool:
        """Attempt to open a fresh capture handle."""
        try:
            capture = self._capture_factory(self.source)
        except Exception as error:
            print(f"[CAMERA] Failed to open source {self.source}: {error}")
            self._capture = None
            return False

        if capture is None or not capture.isOpened():
            _safe_release_capture(capture, self.source)
            self._capture = None
            return False

        self._capture = capture
        return True

    def _wait_and_reconnect(self) -> None:
        """Mark stream reconnecting, release handle, and sleep bounded backoff."""
        self._status = "reconnecting"
        self._release_capture()
        delay = self._reconnect_delays[
            min(self._backoff_index, len(self._reconnect_delays) - 1)
        ]
        self._backoff_index += 1
        print(f"[CAMERA] Stream lost ({self.source}); reconnecting in {delay:.1f}s...")
        self._sleep_func(delay)

    def read_frame(self) -> np.ndarray | None:
        """Read a frame, automatically reconnecting if the stream drops."""
        with self._lock:
            if self._closed:
                return None

            if (self._capture is None or not self._capture.isOpened()) and not self._open_capture():
                self._wait_and_reconnect()
                return None

            capture = self._capture
            if capture is None:
                return None

            ok, frame = capture.read()
            if not ok or frame is None:
                self._wait_and_reconnect()
                return None

            self._backoff_index = 0
            self._status = "connected"
            return frame if self._rotation is None else cv2.rotate(frame, self._rotation)

    def is_connected(self) -> bool:
        """Return True when the underlying OpenCV stream is actively delivering frames."""
        with self._lock:
            return self._status == "connected"

    def status(self) -> str:
        """Return the current connection status label."""
        with self._lock:
            return self._status

    def close(self) -> None:
        """Close the stream permanently and release any open capture handle."""
        with self._lock:
            self._closed = True
            self._release_capture()
            self._status = "closed"

    def flush_buffer(self, max_frames: int = 4) -> None:
        """Drain buffered frames via `grab()` so the next read is fresh."""
        with self._lock:
            if self._closed or self._capture is None or not self._capture.isOpened():
                return
            grab_fn = getattr(self._capture, "grab", None)
            if not callable(grab_fn):
                return
            for _ in range(max(0, max_frames)):
                try:
                    if not grab_fn():
                        break
                except Exception:
                    break


class SyntheticCamera(BaseCamera):
    """Deterministic BGR frame generator for automated tests and camera-free runs."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        scripted_frames: list[np.ndarray] | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self._scripted_frames = list(scripted_frames) if scripted_frames else []
        self._motion_visible = False
        self._closed = False
        self._lock = threading.Lock()

    def set_motion_visible(self, visible: bool) -> None:
        """Toggle a high-contrast intruder rectangle in generated frames."""
        with self._lock:
            self._motion_visible = visible

    def read_frame(self) -> np.ndarray | None:
        """Return the next scripted or synthetic BGR frame, or None once closed."""
        with self._lock:
            if self._closed:
                return None
            if self._scripted_frames:
                return self._scripted_frames.pop(0).copy()

            frame = np.full((self.height, self.width, 3), 60, dtype=np.uint8)
            if self._motion_visible:
                # Bright rectangle covering ~18% of the frame for reliable triggering.
                cv2.rectangle(
                    frame,
                    (160, 100),
                    (460, 360),
                    (235, 235, 235),
                    thickness=-1,
                )
            return frame

    def is_connected(self) -> bool:
        """Return True while the synthetic camera has not been closed."""
        with self._lock:
            return not self._closed

    def status(self) -> str:
        """Return the synthetic camera health label."""
        with self._lock:
            return "closed" if self._closed else "connected (synthetic)"

    def close(self) -> None:
        """Mark the synthetic camera closed."""
        with self._lock:
            self._closed = True


def create_camera(config: WatchdogConfig) -> BaseCamera:
    """Create either a SyntheticCamera or an OpenCV CameraStream from config."""
    if config.camera_source.strip().lower() == "synthetic":
        return SyntheticCamera()
    source = config.camera_source.strip()
    rotate = config.camera_rotate if source.lower().startswith("http") else 0
    return CameraStream(source=source, rotate=rotate)
