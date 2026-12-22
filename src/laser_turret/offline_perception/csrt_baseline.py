"""Offline CSRT baseline on recorded frames.

Mirrors the live tracker's CSRT path (working-image scale and the 90%-visible loss
rule) so results are comparable, but runs on a recording, has no UI, and does not
reacquire after loss: once lost, remaining frames are recorded as missing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from time import perf_counter
from typing import Any

from laser_turret.tracking.single_target import BoundingBox

from .backend import BackendFrameResult, describe_error
from .config import CsrtSettings
from .records import ProcessingStatus
from .video import RecordedFrame

INSTANCE_ID = 1


def create_csrt_tracker(cv2: Any) -> Any:
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    legacy = getattr(cv2, "legacy", None)
    if legacy is not None and hasattr(legacy, "TrackerCSRT_create"):
        return legacy.TrackerCSRT_create()
    raise RuntimeError(
        "CSRT is unavailable. Install opencv-contrib-python with the project's vision extra."
    )


def _visible_fraction(frame_shape: Sequence[int], bbox: Sequence[float]) -> float:
    frame_height, frame_width = frame_shape[:2]
    x, y, width, height = (float(value) for value in bbox)
    if width <= 0.0 or height <= 0.0:
        return 0.0
    visible_width = max(0.0, min(x + width, frame_width) - max(x, 0.0))
    visible_height = max(0.0, min(y + height, frame_height) - max(y, 0.0))
    return visible_width * visible_height / (width * height)


class CsrtBaseline:
    name = "csrt"
    produces_masks = False

    def __init__(
        self,
        settings: CsrtSettings,
        *,
        cv2: Any | None = None,
        tracker_factory: Callable[[Any], Any] = create_csrt_tracker,
    ) -> None:
        if cv2 is None:
            try:
                import cv2
            except ImportError as error:
                raise RuntimeError("OpenCV is required for the CSRT baseline") from error
        self._cv2 = cv2
        self._settings = settings
        self._tracker_factory = tracker_factory

    @property
    def model_revision(self) -> str:
        return f"opencv-csrt-{getattr(self._cv2, '__version__', 'unknown')}"

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.name,
            "model_revision": self.model_revision,
            "tracking_scale": self._settings.tracking_scale,
            "minimum_visible_fraction": self._settings.minimum_visible_fraction,
            "reacquisition": "disabled",
            "output": "bounding_box",
        }

    def peak_memory_bytes(self) -> int | None:
        return None

    def _working(self, image: Any) -> Any:
        scale = self._settings.tracking_scale
        if scale == 1.0:
            return image
        return self._cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=self._cv2.INTER_AREA
        )

    def track(
        self,
        frames: Iterable[RecordedFrame],
        prompt: BoundingBox,
        label: str | None = None,
    ) -> Iterator[BackendFrameResult]:
        del label  # a box tracker has no use for the text label
        scale = self._settings.tracking_scale
        iterator = iter(frames)
        first = next(iterator, None)
        if first is None:
            return
        started = perf_counter()
        try:
            tracker = self._tracker_factory(self._cv2)
            tracker.init(
                self._working(first.image),
                tuple(round(value * scale) for value in prompt.as_xywh()),
            )
        except Exception as error:  # noqa: BLE001 - recorded as a failure, not raised
            yield BackendFrameResult(
                first.frame_index,
                ProcessingStatus.FAILURE,
                perf_counter() - started,
                error=describe_error(error),
            )
            return
        yield BackendFrameResult(
            first.frame_index,
            ProcessingStatus.SUCCESS,
            perf_counter() - started,
            bbox=prompt,
            instance_id=INSTANCE_ID,
        )

        lost = False
        for frame in iterator:
            if lost:
                yield BackendFrameResult(frame.frame_index, ProcessingStatus.MISSING, None)
                continue
            started = perf_counter()
            try:
                working = self._working(frame.image)
                ok, raw_bbox = tracker.update(working)
                visible = _visible_fraction(working.shape, raw_bbox) if ok else 0.0
            except Exception as error:  # noqa: BLE001 - recorded as a failure, not raised
                yield BackendFrameResult(
                    frame.frame_index,
                    ProcessingStatus.FAILURE,
                    perf_counter() - started,
                    error=describe_error(error),
                )
                return
            duration = perf_counter() - started
            if ok and visible >= self._settings.minimum_visible_fraction:
                x, y, width, height = (float(value) / scale for value in raw_bbox)
                yield BackendFrameResult(
                    frame.frame_index,
                    ProcessingStatus.SUCCESS,
                    duration,
                    bbox=BoundingBox(x, y, width, height),
                    instance_id=INSTANCE_ID,
                )
            else:
                lost = True
                yield BackendFrameResult(frame.frame_index, ProcessingStatus.MISSING, duration)
