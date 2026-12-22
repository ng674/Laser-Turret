"""Connect calibrated image-space target samples to a bounded simulated plant."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..control import BoundedPID, ControlMode, DesiredBearing, JointCommand
from ..simulation.plant import PlantState
from ..tracking.single_target import BoundingBox, SingleTargetSample

TRACKABLE_STATES = frozenset({"initialized", "tracking", "reacquired"})


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    """Pinhole calibration for the exact capture resolution.

    ``measured`` is false for synthetic fixtures and provisional values. Live
    camera entry points must load with ``require_measured=True``.
    """

    width_px: int
    height_px: int
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    distortion: tuple[float, ...] = ()
    measured: bool = False
    source: str = "unspecified"

    def __post_init__(self) -> None:
        values = (self.fx_px, self.fy_px, self.cx_px, self.cy_px, *self.distortion)
        if self.width_px <= 0 or self.height_px <= 0:
            raise ValueError("image dimensions must be positive")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("camera calibration values must be finite")
        if self.fx_px <= 0.0 or self.fy_px <= 0.0:
            raise ValueError("camera focal lengths must be positive")
        if not 0.0 <= self.cx_px < self.width_px or not 0.0 <= self.cy_px < self.height_px:
            raise ValueError("principal point must lie inside the calibrated image")

    @classmethod
    def from_json(cls, path: Path, *, require_measured: bool = True) -> CameraIntrinsics:
        record = json.loads(path.read_text(encoding="utf-8"))
        matrix = record["camera_matrix"]
        calibration = cls(
            width_px=int(record["image_size"][0]),
            height_px=int(record["image_size"][1]),
            fx_px=float(matrix[0][0]),
            fy_px=float(matrix[1][1]),
            cx_px=float(matrix[0][2]),
            cy_px=float(matrix[1][2]),
            distortion=tuple(float(value) for value in record.get("distortion", [])),
            measured=bool(record.get("measured", False)),
            source=str(record.get("source", path.name)),
        )
        if require_measured and not calibration.measured:
            raise ValueError("live integration requires a measured camera calibration")
        return calibration

    @classmethod
    def from_horizontal_fov(
        cls,
        width_px: int,
        height_px: int,
        horizontal_fov_deg: float,
        *,
        source: str = "provisional horizontal field of view",
    ) -> CameraIntrinsics:
        """Create an approximate centered pinhole model for simulation demos."""

        if not math.isfinite(horizontal_fov_deg) or not 1.0 < horizontal_fov_deg < 179.0:
            raise ValueError("horizontal field of view must be between 1 and 179 degrees")
        focal_length_px = width_px / (2.0 * math.tan(math.radians(horizontal_fov_deg) / 2.0))
        return cls(
            width_px=width_px,
            height_px=height_px,
            fx_px=focal_length_px,
            fy_px=focal_length_px,
            cx_px=width_px / 2.0,
            cy_px=height_px / 2.0,
            measured=False,
            source=source,
        )


class SimulatedPlant(Protocol):
    @property
    def time_s(self) -> float: ...

    def measure(self) -> tuple[float, float]: ...

    def step(self, command: JointCommand, dt: float) -> PlantState: ...


@dataclass(frozen=True, slots=True)
class FollowerStep:
    frame_id: int
    source_state: str
    reason: str
    bearing: DesiredBearing | None
    command: JointCommand
    plant: PlantState


class PinholeBearingAdapter:
    """Convert an undistorted pixel into camera line-of-sight pan/tilt angles."""

    def __init__(self, intrinsics: CameraIntrinsics) -> None:
        self.intrinsics = intrinsics

    def bearing(self, *, timestamp_s: float, x_px: float, y_px: float) -> DesiredBearing:
        if not math.isfinite(timestamp_s) or not math.isfinite(x_px) or not math.isfinite(y_px):
            return DesiredBearing(timestamp_s, 0.0, 0.0, valid=False)
        if (
            not 0.0 <= x_px < self.intrinsics.width_px
            or not 0.0 <= y_px < self.intrinsics.height_px
        ):
            return DesiredBearing(timestamp_s, 0.0, 0.0, valid=False)
        x_px, y_px = self._undistort(x_px, y_px)
        pan_rad = math.atan2(x_px - self.intrinsics.cx_px, self.intrinsics.fx_px)
        tilt_rad = math.atan2(self.intrinsics.cy_px - y_px, self.intrinsics.fy_px)
        return DesiredBearing(timestamp_s, pan_rad, tilt_rad, valid=True)

    def _undistort(self, x_px: float, y_px: float) -> tuple[float, float]:
        if not self.intrinsics.distortion or all(
            abs(value) <= 1e-15 for value in self.intrinsics.distortion
        ):
            return x_px, y_px
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise RuntimeError("nonzero distortion correction requires the vision extra") from error
        camera_matrix = np.asarray(
            [
                [self.intrinsics.fx_px, 0.0, self.intrinsics.cx_px],
                [0.0, self.intrinsics.fy_px, self.intrinsics.cy_px],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        point = np.asarray([[[x_px, y_px]]], dtype=float)
        distortion = np.asarray(self.intrinsics.distortion, dtype=float)
        corrected = cv2.undistortPoints(point, camera_matrix, distortion, P=camera_matrix)
        return float(corrected[0, 0, 0]), float(corrected[0, 0, 1])


class VisionSimulationFollower:
    """Drive a safe simulated plant from replayable single-target samples."""

    def __init__(
        self,
        plant: SimulatedPlant,
        intrinsics: CameraIntrinsics,
        *,
        controller: BoundedPID | None = None,
    ) -> None:
        self.plant = plant
        self.adapter = PinholeBearingAdapter(intrinsics)
        self.controller = controller or BoundedPID()
        self._source_to_plant_offset_s: float | None = None
        self._last_source_timestamp_s: float | None = None

    def set_mode(self, mode: ControlMode) -> None:
        self.controller.set_mode(mode)

    def step(self, sample: SingleTargetSample, dt: float) -> FollowerStep:
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be a non-negative finite number")
        if (
            self._last_source_timestamp_s is not None
            and sample.timestamp_s < self._last_source_timestamp_s
        ):
            raise ValueError("source timestamps must be non-decreasing")
        self._last_source_timestamp_s = sample.timestamp_s
        if self._source_to_plant_offset_s is None:
            self._source_to_plant_offset_s = self.plant.time_s - sample.timestamp_s
        mapped_timestamp_s = sample.timestamp_s + self._source_to_plant_offset_s
        bearing, reason = self._bearing(sample, mapped_timestamp_s)
        measured_pan, measured_tilt = self.plant.measure()
        command = self.controller.update(
            bearing,
            measured_pan,
            measured_tilt,
            self.plant.time_s,
        )
        if command.mode is ControlMode.HOLD and reason == "tracking":
            reason = "stale_or_invalid"
        state = self.plant.step(command, dt)
        return FollowerStep(
            frame_id=sample.frame_id,
            source_state=sample.state,
            reason=reason,
            bearing=bearing,
            command=command,
            plant=state,
        )

    def _bearing(
        self, sample: SingleTargetSample, mapped_timestamp_s: float
    ) -> tuple[DesiredBearing | None, str]:
        if sample.state not in TRACKABLE_STATES:
            return None, f"target_{sample.state}"
        if sample.aim_x is None or sample.aim_y is None:
            return None, "missing_aim_point"
        bearing = self.adapter.bearing(
            timestamp_s=mapped_timestamp_s,
            x_px=sample.aim_x,
            y_px=sample.aim_y,
        )
        return bearing, "tracking" if bearing.valid else "pixel_out_of_range"


def sample_from_record(record: dict[str, object]) -> SingleTargetSample:
    bbox_record = record.get("bbox")
    bbox = None
    if isinstance(bbox_record, dict):
        bbox = BoundingBox(
            float(bbox_record["x"]),
            float(bbox_record["y"]),
            float(bbox_record["width"]),
            float(bbox_record["height"]),
        )
    return SingleTargetSample(
        frame_id=int(record["frame_id"]),
        timestamp_s=float(record["timestamp_s"]),
        target_id=int(record["target_id"]),
        label=str(record["label"]),
        state=str(record["state"]),
        bbox=bbox,
        measured_x=_optional_float(record.get("measured_x")),
        measured_y=_optional_float(record.get("measured_y")),
        aim_x=_optional_float(record.get("aim_x")),
        aim_y=_optional_float(record.get("aim_y")),
        filtered_x=float(record["filtered_x"]),
        filtered_y=float(record["filtered_y"]),
        velocity_x_px_s=float(record["velocity_x_px_s"]),
        velocity_y_px_s=float(record["velocity_y_px_s"]),
        position_variance=float(record["position_variance"]),
        misses=int(record["misses"]),
        processing_latency_ms=_optional_float(record.get("processing_latency_ms")),
    )


def load_target_samples(path: Path) -> list[SingleTargetSample]:
    samples = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("event") == "target_sample":
                samples.append(sample_from_record(record))
    return samples


def _optional_float(value: object) -> float | None:
    return None if value is None else float(value)


def replay_samples(
    follower: VisionSimulationFollower,
    samples: Iterable[SingleTargetSample],
    *,
    first_dt_s: float = 1.0 / 30.0,
) -> list[FollowerStep]:
    results = []
    previous_timestamp_s: float | None = None
    for sample in samples:
        dt = (
            first_dt_s
            if previous_timestamp_s is None
            else sample.timestamp_s - previous_timestamp_s
        )
        results.append(follower.step(sample, dt))
        previous_timestamp_s = sample.timestamp_s
    return results
