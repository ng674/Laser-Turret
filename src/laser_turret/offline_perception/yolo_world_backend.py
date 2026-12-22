"""YOLO-World over recorded video, compared with the CSRT baseline.

YOLO-World is a per-frame open-vocabulary detector, not a tracker. The session
label is the text prompt (``plush_toy`` becomes ``plush toy`` unless an alias is
configured). The manual prompt box starts a single-object association that
follows the closest matching detection from frame to frame. Like the CSRT
baseline it never reacquires after the track is lost, so the two are compared on
the same terms. Output is boxes only; mask metrics are not applicable.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from time import perf_counter

from laser_turret.tracking.single_target import BoundingBox
from laser_turret.yolo_world import (
    DetectionEngine,
    SingleObjectAssociator,
    UltralyticsYoloWorld,
    box_iou,
)

from .backend import BackendFrameResult, describe_error
from .config import YoloWorldSettings
from .records import ProcessingStatus
from .video import RecordedFrame

INSTANCE_ID = 1


class YoloWorldBackend:
    name = "yolo_world"
    produces_masks = False

    def __init__(self, settings: YoloWorldSettings, *, engine: DetectionEngine | None = None):
        self._settings = settings
        self._engine = engine if engine is not None else UltralyticsYoloWorld(settings.detector)

    @property
    def model_revision(self) -> str:
        return self._engine.model_revision

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.name,
            "output": "box",
            "reacquisition": "disabled",
            "association": {
                "accept_confidence": self._settings.association.accept_confidence,
                "min_iou": self._settings.association.min_iou,
                "gate_diagonals": self._settings.association.gate_diagonals,
                "max_missed_frames": self._settings.association.max_missed_frames,
            },
            "prompt_aliases": dict(self._settings.prompt_aliases),
            **self._engine.describe(),
        }

    def peak_memory_bytes(self) -> int | None:
        return self._engine.peak_memory_bytes()

    def track(
        self,
        frames: Iterable[RecordedFrame],
        prompt: BoundingBox,
        label: str | None = None,
    ) -> Iterator[BackendFrameResult]:
        if label is None:
            raise ValueError("YOLO-World needs the session label as its text prompt")
        text = self._settings.prompt_text(label)
        associator = SingleObjectAssociator(self._settings.association)
        frame: RecordedFrame | None = None
        iterator = iter(frames)
        first = True
        while True:
            # Decoding errors are data problems, not model results: let them propagate.
            frame = next(iterator, None)
            if frame is None:
                return
            if not first and associator.lost:
                yield BackendFrameResult(frame.frame_index, ProcessingStatus.MISSING, None)
                continue
            started = perf_counter()
            try:
                if first:
                    self._engine.set_classes([text])
                detections = [d for d in self._engine.detect(frame.image) if d.label == text]
            except Exception as error:  # noqa: BLE001 - e.g. out of memory: record, end session
                yield BackendFrameResult(
                    frame.frame_index,
                    ProcessingStatus.FAILURE,
                    perf_counter() - started,
                    error=describe_error(error),
                )
                return
            duration = perf_counter() - started
            if first:
                # The prompt box is the shared input; report how well a detection agrees.
                first = False
                associator.start(prompt)
                agreeing = [d for d in detections if box_iou(d.box, prompt) > 0.0]
                best = max(agreeing, key=lambda d: box_iou(d.box, prompt), default=None)
                yield BackendFrameResult(
                    frame.frame_index,
                    ProcessingStatus.SUCCESS,
                    duration,
                    bbox=prompt,
                    instance_id=INSTANCE_ID,
                    confidence=best.score if best is not None else None,
                )
                continue
            match = associator.update(detections)
            if match is None:
                yield BackendFrameResult(frame.frame_index, ProcessingStatus.MISSING, duration)
                continue
            yield BackendFrameResult(
                frame.frame_index,
                ProcessingStatus.SUCCESS,
                duration,
                bbox=match.box,
                instance_id=INSTANCE_ID,
                confidence=match.score,
            )
