from __future__ import annotations

from dataclasses import asdict, dataclass

from .kalman import ConstantVelocityKalman2D


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned image-space bounding box in pixels."""

    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("bounding-box width and height must be positive")

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0

    def as_xywh(self) -> tuple[float, float, float, float]:
        return self.x, self.y, self.width, self.height


@dataclass(frozen=True, slots=True)
class SingleTargetSample:
    """One timestamped sample from a manually initialized target track."""

    frame_id: int
    timestamp_s: float
    target_id: int
    label: str
    state: str
    bbox: BoundingBox | None
    measured_x: float | None
    measured_y: float | None
    aim_x: float | None
    aim_y: float | None
    filtered_x: float
    filtered_y: float
    velocity_x_px_s: float
    velocity_y_px_s: float
    position_variance: float
    misses: int
    processing_latency_ms: float | None

    def to_record(self) -> dict[str, object]:
        record = asdict(self)
        record["bbox"] = asdict(self.bbox) if self.bbox is not None else None
        return record


class SingleTargetEstimator:
    """Kalman-smoothed image-space state for one manually selected target."""

    def __init__(
        self,
        label: str,
        *,
        target_id: int = 1,
        process_variance: float = 30.0,
        measurement_variance: float = 16.0,
    ) -> None:
        if not label:
            raise ValueError("label must not be empty")
        self.label = label
        self.target_id = target_id
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self._filter: ConstantVelocityKalman2D | None = None
        self._timestamp_s: float | None = None
        self._misses = 0

    @property
    def initialized(self) -> bool:
        return self._filter is not None

    def initialize(
        self, bbox: BoundingBox, timestamp_s: float, frame_id: int
    ) -> SingleTargetSample:
        center_x, center_y = bbox.center
        self._filter = ConstantVelocityKalman2D(
            center_x,
            center_y,
            process_variance=self.process_variance,
            measurement_variance=self.measurement_variance,
        )
        self._timestamp_s = timestamp_s
        self._misses = 0
        return self._sample(
            frame_id,
            timestamp_s,
            "initialized",
            bbox,
            center_x,
            center_y,
            processing_latency_ms=None,
        )

    def update(
        self,
        bbox: BoundingBox,
        timestamp_s: float,
        frame_id: int,
        *,
        processing_latency_ms: float | None = None,
    ) -> SingleTargetSample:
        filter_, dt = self._prepare_update(timestamp_s)
        filter_.predict(dt)
        center_x, center_y = bbox.center
        filter_.update(center_x, center_y)
        self._misses = 0
        return self._sample(
            frame_id,
            timestamp_s,
            "tracking",
            bbox,
            center_x,
            center_y,
            processing_latency_ms=processing_latency_ms,
        )

    def miss(
        self,
        timestamp_s: float,
        frame_id: int,
        *,
        processing_latency_ms: float | None = None,
    ) -> SingleTargetSample:
        filter_, dt = self._prepare_update(timestamp_s)
        filter_.predict(dt)
        self._misses += 1
        return self._sample(
            frame_id,
            timestamp_s,
            "lost",
            None,
            None,
            None,
            processing_latency_ms=processing_latency_ms,
        )

    def _prepare_update(self, timestamp_s: float) -> tuple[ConstantVelocityKalman2D, float]:
        if self._filter is None or self._timestamp_s is None:
            raise RuntimeError("target estimator has not been initialized")
        dt = timestamp_s - self._timestamp_s
        if dt < 0.0:
            raise ValueError("timestamps must be monotonic")
        self._timestamp_s = timestamp_s
        return self._filter, dt

    def _sample(
        self,
        frame_id: int,
        timestamp_s: float,
        state: str,
        bbox: BoundingBox | None,
        measured_x: float | None,
        measured_y: float | None,
        *,
        processing_latency_ms: float | None,
    ) -> SingleTargetSample:
        if self._filter is None:
            raise RuntimeError("target estimator has not been initialized")
        filtered_x, filtered_y = self._filter.position
        velocity_x, velocity_y = self._filter.velocity
        return SingleTargetSample(
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            target_id=self.target_id,
            label=self.label,
            state=state,
            bbox=bbox,
            measured_x=measured_x,
            measured_y=measured_y,
            aim_x=measured_x,
            aim_y=measured_y,
            filtered_x=filtered_x,
            filtered_y=filtered_y,
            velocity_x_px_s=velocity_x,
            velocity_y_px_s=velocity_y,
            position_variance=self._filter.position_variance,
            misses=self._misses,
            processing_latency_ms=processing_latency_ms,
        )
