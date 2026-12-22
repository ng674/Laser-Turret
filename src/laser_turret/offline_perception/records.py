"""Evaluation-only prediction records for the offline perception study.

These records are deliberately distinct from the live ``SingleTargetSample`` log and
from every controller message: they carry a schema tag, are written to a separate
output tree, and have no aim, bearing, command, or hardware fields. Parsing is strict,
so a record with any unexpected field is rejected rather than silently accepted.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from math import isfinite
from pathlib import Path, PurePosixPath
from typing import Any

from laser_turret.tracking.single_target import BoundingBox

PREDICTION_SCHEMA = "laser_turret.offline_perception.prediction/v1"


class ProcessingStatus(StrEnum):
    SUCCESS = "success"
    """The backend produced a box and/or mask for this frame."""
    MISSING = "missing"
    """The backend ran (or had already lost the target) and reported no object."""
    FAILURE = "failure"
    """The backend raised an error; ``error`` explains it."""
    NOT_EVALUATED = "not_evaluated"
    """The frame was deliberately skipped."""


@dataclass(frozen=True, slots=True)
class OfflinePrediction:
    """One backend result for one recorded frame, in source-image pixels."""

    session_id: str
    frame_index: int
    source_timestamp_s: float
    backend: str
    model_revision: str
    status: ProcessingStatus
    processing_duration_s: float | None = None
    bbox: BoundingBox | None = None
    mask_ref: str | None = None
    mask_area_px: int | None = None
    instance_id: int | None = None
    confidence: float | None = None
    annotation_ref: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, ProcessingStatus):
            object.__setattr__(self, "status", ProcessingStatus(self.status))
        if not self.session_id:
            raise ValueError("session_id must not be empty")
        if not self.backend:
            raise ValueError("backend must not be empty")
        if self.frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if not isfinite(self.source_timestamp_s) or self.source_timestamp_s < 0.0:
            raise ValueError("source_timestamp_s must be finite and non-negative")
        if self.processing_duration_s is not None and (
            not isfinite(self.processing_duration_s) or self.processing_duration_s < 0.0
        ):
            raise ValueError("processing_duration_s must be finite and non-negative")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if self.mask_ref is not None:
            reference = PurePosixPath(self.mask_ref)
            if reference.is_absolute() or ".." in reference.parts:
                raise ValueError("mask_ref must be a relative path inside the run directory")
        if self.mask_area_px is not None and (self.mask_ref is None or self.mask_area_px < 0):
            raise ValueError("mask_area_px requires a mask_ref and must be non-negative")

        has_output = self.bbox is not None or self.mask_ref is not None
        if self.status is ProcessingStatus.SUCCESS and not has_output:
            raise ValueError("a successful prediction needs a bounding box or a mask")
        if self.status is not ProcessingStatus.SUCCESS and (
            has_output or self.instance_id is not None
        ):
            raise ValueError("only successful predictions may carry a box, mask, or instance")
        if self.status is ProcessingStatus.FAILURE and not self.error:
            raise ValueError("a failure record must describe the error")
        if self.status is not ProcessingStatus.FAILURE and self.error is not None:
            raise ValueError("only failure records may carry an error")

    def to_record(self) -> dict[str, object]:
        record: dict[str, object] = {"schema": PREDICTION_SCHEMA}
        for field in fields(self):
            record[field.name] = getattr(self, field.name)
        record["status"] = self.status.value
        record["bbox"] = asdict(self.bbox) if self.bbox is not None else None
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> OfflinePrediction:
        schema = record.get("schema")
        if schema != PREDICTION_SCHEMA:
            raise ValueError(f"not an offline prediction record (schema={schema!r})")
        known = {field.name for field in fields(cls)}
        unexpected = set(record) - known - {"schema"}
        if unexpected:
            raise ValueError(f"unexpected fields in offline prediction record: {sorted(unexpected)}")
        values = {name: record[name] for name in known if name in record}
        bbox = values.get("bbox")
        if bbox is not None:
            values["bbox"] = BoundingBox(
                float(bbox["x"]), float(bbox["y"]), float(bbox["width"]), float(bbox["height"])
            )
        return cls(**values)


def write_predictions(path: Path, predictions: Iterable[OfflinePrediction]) -> int:
    """Write records as JSON lines; refuses to overwrite an existing file."""

    count = 0
    with path.open("x", encoding="utf-8") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction.to_record(), sort_keys=True) + "\n")
            count += 1
    return count


def read_predictions(path: Path) -> list[OfflinePrediction]:
    predictions: list[OfflinePrediction] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                predictions.append(OfflinePrediction.from_record(json.loads(line)))
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return predictions
