from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from time import monotonic
from typing import Any, Self


@dataclass(frozen=True, slots=True)
class FramePacket:
    """A camera frame with a session-relative monotonic timestamp."""

    frame_id: int
    timestamp_s: float
    received_monotonic_s: float
    image: Any


class CaptureRateMonitor:
    """Rolling frame-rate estimate based on monotonic arrival timestamps."""

    def __init__(self, window_size: int = 90) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least two")
        self._timestamps: deque[float] = deque(maxlen=window_size)

    def add(self, timestamp_s: float) -> None:
        if self._timestamps and timestamp_s < self._timestamps[-1]:
            raise ValueError("timestamps must be monotonic")
        self._timestamps.append(timestamp_s)

    def reset(self) -> None:
        self._timestamps.clear()

    @property
    def frames_per_second(self) -> float | None:
        if len(self._timestamps) < 2:
            return None
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return None
        return (len(self._timestamps) - 1) / elapsed

    @property
    def sample_count(self) -> int:
        return len(self._timestamps)


class OpenCVCameraSource:
    """OpenCV/AVFoundation source for the live macOS development viewer."""

    def __init__(
        self,
        camera_index: int = 0,
        *,
        width: int = 1280,
        height: int = 720,
        frames_per_second: float = 30.0,
    ) -> None:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError(
                "OpenCV is required; install the vision environment with "
                "python -m pip install -e '.[vision,dev]'"
            ) from error

        self._cv2 = cv2
        self._capture = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        if not self._capture.isOpened():
            raise RuntimeError(f"could not open camera index {camera_index}")

        # Request the compressed-capable HD path. The measured rate is still
        # shown in the UI because camera drivers may ignore requested values.
        self._capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        self._capture.set(cv2.CAP_PROP_FPS, frames_per_second)
        self._started_at = monotonic()
        self._next_frame_id = 0

    def read(self) -> FramePacket | None:
        ok, image = self._capture.read()
        received_at = monotonic()
        timestamp_s = received_at - self._started_at
        if not ok or image is None:
            return None
        packet = FramePacket(self._next_frame_id, timestamp_s, received_at, image)
        self._next_frame_id += 1
        return packet

    @property
    def reported_mode(self) -> tuple[int, int, float]:
        cv2 = self._cv2
        return (
            round(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            round(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            self._capture.get(cv2.CAP_PROP_FPS),
        )

    @property
    def frames_read(self) -> int:
        return self._next_frame_id

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
