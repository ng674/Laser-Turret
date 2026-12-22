"""Recorded-video input for the offline study.

This module never opens a camera or a network stream. A path must name an existing
video file; integer camera indexes, digit strings, device nodes, and URLs are refused.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".avi", ".mkv", ".m4v"})
TIME_BASE = "container_nominal_fps"
"""Source timestamps are ``frame_index / container_fps``: one deterministic time base
belonging to the recording, never inference wall-clock time."""


@dataclass(frozen=True, slots=True)
class RecordedFrame:
    frame_index: int
    source_timestamp_s: float
    image: Any
    """BGR uint8 array, as decoded by OpenCV."""


def validate_recording_path(path: object) -> Path:
    """Return ``path`` as a recorded video file, or raise if it could be a live source."""

    if isinstance(path, int):  # includes bool
        raise TypeError("camera indexes are not accepted; offline perception reads recorded files")
    if not isinstance(path, (str, Path)):
        raise TypeError(f"expected a video file path, got {type(path).__name__}")
    text = str(path).strip()
    if "://" in text:
        raise ValueError("stream URLs are not accepted; offline perception reads recorded files")
    if text.isdigit():
        raise ValueError("camera indexes are not accepted; offline perception reads recorded files")
    candidate = Path(text)
    if candidate.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError(
            f"{candidate} is not a recognised video file ({', '.join(sorted(VIDEO_SUFFIXES))})"
        )
    if not candidate.is_file():
        raise FileNotFoundError(f"recording not found: {candidate}")
    return candidate


class RecordedVideoReader:
    """Sequentially decode a recorded video file."""

    def __init__(self, path: object, *, cv2: Any | None = None) -> None:
        self.path = validate_recording_path(path)
        if cv2 is None:
            try:
                import cv2
            except ImportError as error:
                raise RuntimeError(
                    "OpenCV is required to decode recordings; install the vision extra"
                ) from error
        self._cv2 = cv2
        self._capture = cv2.VideoCapture(str(self.path))
        if not self._capture.isOpened():
            raise RuntimeError(f"could not open recording: {self.path}")
        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        if not self.fps > 0.0:
            self._capture.release()
            raise ValueError(f"recording has no usable frame rate: {self.path}")
        self.width = round(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = round(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = round(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))

    def frames(self, start_index: int = 0, max_frames: int | None = None) -> Iterator[RecordedFrame]:
        """Yield frames from ``start_index`` onward.

        Frames are decoded sequentially from the start instead of seeking, because
        seeking in some containers lands on the nearest keyframe and would shift frame
        indexes relative to the live session log and its ground truth.
        """

        if start_index < 0:
            raise ValueError("start_index must be non-negative")
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive")
        index = 0
        yielded = 0
        while True:
            ok, image = self._capture.read()
            if not ok or image is None:
                return
            if index >= start_index:
                yield RecordedFrame(index, index / self.fps, image)
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    return
            index += 1

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def recorded_frames(
    path: Path, start_index: int, max_frames: int | None
) -> Iterator[RecordedFrame]:
    """Frame iterator that releases the decoder when exhausted or closed."""

    with RecordedVideoReader(path) as reader:
        yield from reader.frames(start_index, max_frames)
