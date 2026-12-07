"""Webcam capture and lifecycle management using OpenCV."""

from typing import Callable, Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or configured."""


class CameraDisconnectedError(CameraError):
    """Raised when an active webcam stream drops unexpectedly."""


class CameraManager:
    """Manages webcam initialization, frame capture, mirroring, and cleanup."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        mirror_mode: bool = True,
        max_consecutive_failures: int = 10,
        capture_factory: Optional[Callable[[int], object]] = None,
    ) -> None:
        if camera_index < 0:
            raise CameraError(
                f"Invalid camera index {camera_index}. Camera index must be >= 0."
            )
        if width <= 0 or height <= 0:
            raise CameraError(
                f"Invalid resolution {width}x{height}. Width and height must be positive."
            )

        self.camera_index = camera_index
        self.requested_width = width
        self.requested_height = height
        self.mirror_mode = mirror_mode
        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self._capture_factory = capture_factory or cv2.VideoCapture

        self._cap = None
        self._consecutive_failures = 0
        self.actual_width = width
        self.actual_height = height

    @property
    def is_opened(self) -> bool:
        """Return True if the underlying capture device is currently open."""
        return self._cap is not None and bool(self._cap.isOpened())

    def open(self) -> None:
        """Open the webcam, apply resolution settings, and verify capture readiness."""
        if self.is_opened:
            return

        try:
            cap = self._capture_factory(self.camera_index)
        except Exception as exc:
            raise CameraError(
                f"Failed to initialize camera index {self.camera_index}: {exc}"
            ) from exc

        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise CameraError(
                f"Could not open webcam at index {self.camera_index}. "
                "Verify that a webcam is connected, not in use by another app, "
                "camera permissions are enabled in OS privacy settings, and the "
                "camera index is valid."
            )

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))

        reported_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.requested_width)
        reported_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.requested_height)
        self.actual_width = reported_w if reported_w > 0 else self.requested_width
        self.actual_height = reported_h if reported_h > 0 else self.requested_height
        self._cap = cap
        self._consecutive_failures = 0

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Capture a single frame and optionally mirror it horizontally.

        Raises:
            CameraError: If the camera has not been opened.
            CameraDisconnectedError: If repeated frame reads fail mid-stream.
        """
        if not self.is_opened:
            raise CameraError("Camera is not opened. Call open() before reading frames.")

        success, frame = self._cap.read()
        if not success or frame is None or frame.size == 0:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.max_consecutive_failures:
                raise CameraDisconnectedError(
                    f"Webcam at index {self.camera_index} disconnected or stopped "
                    f"returning frames after {self._consecutive_failures} attempts."
                )
            return False, None

        self._consecutive_failures = 0
        self.actual_height, self.actual_width = frame.shape[:2]

        if self.mirror_mode:
            frame = cv2.flip(frame, 1)

        return True, frame

    def release(self) -> None:
        """Release the webcam handle safely."""
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def __enter__(self) -> "CameraManager":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
