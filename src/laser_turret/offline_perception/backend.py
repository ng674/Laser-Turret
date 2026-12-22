"""Shared interface for offline perception backends.

A backend receives recorded frames, starting with the prompt frame, plus the prompt
box. It yields image-space results only. It has no access to cameras, controllers,
or hardware, and the runner is the only component that knows which backend is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from laser_turret.tracking.single_target import BoundingBox

from .records import ProcessingStatus
from .video import RecordedFrame


@dataclass(frozen=True, slots=True)
class BackendFrameResult:
    frame_index: int
    status: ProcessingStatus
    processing_duration_s: float | None
    """Backend compute time for this frame; ``None`` when nothing was computed."""
    bbox: BoundingBox | None = None
    mask: Any | None = None
    """Boolean HxW array in source-image pixels, or ``None``."""
    instance_id: int | None = None
    confidence: float | None = None
    error: str | None = None


class OfflineBackend(Protocol):
    name: str
    produces_masks: bool

    @property
    def model_revision(self) -> str: ...

    def describe(self) -> dict[str, object]: ...

    def track(
        self,
        frames: Iterable[RecordedFrame],
        prompt: BoundingBox,
        label: str | None = None,
    ) -> Iterator[BackendFrameResult]:
        """Track the prompted object; the first frame is the prompt frame.

        ``label`` is the session's object label (a text prompt for open-vocabulary
        backends; box trackers ignore it).
        """
        ...

    def peak_memory_bytes(self) -> int | None:
        """Peak accelerator memory during the most recent ``track`` call, if measured."""
        ...


def describe_error(error: BaseException) -> str:
    message = str(error).strip().splitlines()
    return f"{type(error).__name__}: {message[0]}" if message else type(error).__name__
