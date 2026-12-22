"""Tossed-object world for the light-beam turret experiment (docs/SKEET_PPO.md).

"Skeet" here means someone tosses an object (an apple, a ball) in front of the
turret and the turret tries to put a short light pulse on it. Light arrives
instantly, so there is no projectile lead. The only prediction needed covers
camera/detector latency and actuator lag. Every physical value in this module is a
provisional simulation stand-in, not a measurement.

Frames: the turret is at the origin, ``x`` points along the home direction, ``y``
to the right, ``z`` up, so ``pan = atan2(y, x)`` is positive to the right and
``tilt`` is positive up, matching the repository convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

CAMERA_MOUNTS = ("fixed", "turret")


@dataclass(frozen=True, slots=True)
class LaunchConfig:
    """Distribution of hand tosses in front of the turret (provisional)."""

    range_m: tuple[float, float] = (3.0, 4.5)
    azimuth_rad: tuple[float, float] = (-0.35, 0.35)
    release_height_m: tuple[float, float] = (-0.2, 0.2)
    """Release height relative to the turret's tilt axis."""
    lateral_speed_mps: tuple[float, float] = (-1.0, 1.0)
    radial_speed_mps: tuple[float, float] = (-0.5, 0.5)
    vertical_speed_mps: tuple[float, float] = (3.0, 4.5)


@dataclass(frozen=True, slots=True)
class SensorConfig:
    """Camera plus a range estimate from the object's apparent size (provisional)."""

    mount: str = "fixed"
    """``fixed``: the camera does not move with the turret (the planned C920
    mounting). ``turret``: the view follows the turret's aim."""
    camera_pitch_rad: float = 0.15
    """Fixed camera's upward pitch; its optical axis has pan 0."""
    half_fov_pan_rad: float = 0.61
    half_fov_tilt_rad: float = 0.38
    bearing_noise_rad: float = 0.002
    range_noise_fraction: float = 0.08
    detection_probability: float = 0.95
    latency_s: float = 0.066
    """Capture-to-detection delay: each measurement shows the object this long ago."""
    confidence_smoothing: float = 0.3


@dataclass(frozen=True, slots=True)
class SkeetWorldConfig:
    dt_s: float = 1.0 / 30.0
    gravity_mps2: float = 9.81
    ground_z_m: float = -0.5
    """Below this height the toss is over (caught or dropped)."""
    hit_radius_m: float = 0.04
    """Target radius: an apple is about 8 cm across."""
    pulse_s: float = 0.05
    """Light pulse length; the Pico caps a pulse at 0.1 s."""
    model_gravity: bool = True
    """The Kalman filter predicts with gravity as a known input."""
    kalman_accel_std_mps2: float = 2.0
    kalman_initial_velocity_std_mps: float = 3.0
    launch: LaunchConfig = field(default_factory=LaunchConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)

    def __post_init__(self) -> None:
        if self.dt_s <= 0.0 or self.hit_radius_m <= 0.0:
            raise ValueError("dt and hit radius must be positive")
        if not 0.0 < self.pulse_s <= 0.1:
            raise ValueError("pulse_s must be in (0, 0.1]")
        if self.sensor.mount not in CAMERA_MOUNTS:
            raise ValueError(f"sensor.mount must be one of {CAMERA_MOUNTS}")
        if not 0.0 < self.sensor.confidence_smoothing <= 1.0:
            raise ValueError("confidence_smoothing must be in (0, 1]")
        if not 0.0 <= self.sensor.detection_probability <= 1.0:
            raise ValueError("detection_probability must be in [0, 1]")
        if self.sensor.latency_s < 0.0:
            raise ValueError("latency_s must be non-negative")

    @property
    def gravity_vector(self) -> np.ndarray:
        return np.array([0.0, 0.0, -self.gravity_mps2])

    @property
    def modelled_acceleration(self) -> np.ndarray:
        return self.gravity_vector if self.model_gravity else np.zeros(3)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def bearing_of(point: np.ndarray) -> tuple[float, float]:
    """Pan and tilt (radians) that point the turret at ``point``."""

    x, y, z = (float(value) for value in point)
    return math.atan2(y, x), math.atan2(z, math.hypot(x, y))


def aim_direction(pan_rad: float, tilt_rad: float) -> np.ndarray:
    cos_tilt = math.cos(tilt_rad)
    return np.array(
        [cos_tilt * math.cos(pan_rad), cos_tilt * math.sin(pan_rad), math.sin(tilt_rad)]
    )


def angular_radius_deg(radius_m: float, point: np.ndarray) -> float:
    return math.degrees(math.atan2(radius_m, float(np.linalg.norm(point))))


@dataclass(frozen=True, slots=True)
class TargetTrajectory:
    """Ballistic toss: ``p(t) = p0 + v0 t + a t^2 / 2`` (no drag)."""

    position0: np.ndarray
    velocity0: np.ndarray
    acceleration: np.ndarray

    def position(self, time_s: float | np.ndarray) -> np.ndarray:
        t = np.asarray(time_s, dtype=float)[..., None]
        return self.position0 + self.velocity0 * t + 0.5 * self.acceleration * t * t

    def velocity(self, time_s: float) -> np.ndarray:
        return self.velocity0 + self.acceleration * time_s


def sample_trajectory(rng: np.random.Generator, config: SkeetWorldConfig) -> TargetTrajectory:
    launch = config.launch
    distance = rng.uniform(*launch.range_m)
    azimuth = rng.uniform(*launch.azimuth_rad)
    height = rng.uniform(*launch.release_height_m)
    forward = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    lateral = np.array([-math.sin(azimuth), math.cos(azimuth), 0.0])
    position0 = distance * forward + np.array([0.0, 0.0, height])
    velocity0 = (
        rng.uniform(*launch.lateral_speed_mps) * lateral
        + rng.uniform(*launch.radial_speed_mps) * forward
        + np.array([0.0, 0.0, rng.uniform(*launch.vertical_speed_mps)])
    )
    return TargetTrajectory(position0, velocity0, config.gravity_vector)


def predict_point(
    position: np.ndarray, velocity: np.ndarray, acceleration: np.ndarray, horizon_s: float
) -> np.ndarray:
    return position + velocity * horizon_s + 0.5 * acceleration * horizon_s * horizon_s


@dataclass(frozen=True, slots=True)
class BeamResult:
    hit: bool
    miss_distance_m: float
    """Closest distance between the beam and the target centre during the pulse."""
    time_offset_s: float
    """When, after the pulse started, that closest approach happened."""


def ray_distance(point: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Distance from points (``...x3``) to the ray from the origin along ``direction``."""

    along = point @ direction
    perpendicular = np.linalg.norm(point - along[..., None] * direction, axis=-1)
    return np.where(along > 0.0, perpendicular, np.linalg.norm(point, axis=-1))


def resolve_beam(
    trajectory: TargetTrajectory,
    fire_time_s: float,
    pan_rad: float,
    tilt_rad: float,
    hit_radius_m: float,
    pulse_s: float,
    *,
    resolution_s: float = 0.002,
) -> BeamResult:
    """Hit if the light ray passes within ``hit_radius_m`` of the target centre at
    any time while the pulse is on (aim held fixed for the pulse)."""

    times = np.arange(0.0, pulse_s + resolution_s / 2.0, resolution_s)
    direction = aim_direction(pan_rad, tilt_rad)
    distances = ray_distance(trajectory.position(fire_time_s + times), direction)
    index = int(np.argmin(distances))
    miss = float(distances[index])
    return BeamResult(miss < hit_radius_m, miss, float(times[index]))


@dataclass(frozen=True, slots=True)
class Measurement:
    position: np.ndarray
    covariance: np.ndarray


class SkeetSensor:
    """Noisy bearing and range of the target, only inside the camera's view."""

    def __init__(self, config: SensorConfig, rng: np.random.Generator) -> None:
        self.config = config
        self._rng = rng

    def in_view(self, point: np.ndarray, pan_rad: float, tilt_rad: float) -> bool:
        if self.config.mount == "fixed":
            pan_rad, tilt_rad = 0.0, self.config.camera_pitch_rad
        target_pan, target_tilt = bearing_of(point)
        return (
            abs(wrap_angle(target_pan - pan_rad)) <= self.config.half_fov_pan_rad
            and abs(target_tilt - tilt_rad) <= self.config.half_fov_tilt_rad
        )

    def observe(
        self, point: np.ndarray, pan_rad: float, tilt_rad: float, *, force: bool = False
    ) -> Measurement | None:
        if not force:
            if not self.in_view(point, pan_rad, tilt_rad):
                return None
            if self._rng.random() > self.config.detection_probability:
                return None
        config = self.config
        azimuth, elevation = bearing_of(point)
        distance = float(np.linalg.norm(point))
        azimuth += self._rng.normal(0.0, config.bearing_noise_rad)
        elevation += self._rng.normal(0.0, config.bearing_noise_rad)
        distance *= 1.0 + self._rng.normal(0.0, config.range_noise_fraction)
        measured = distance * aim_direction(azimuth, elevation)
        return Measurement(measured, spherical_covariance(measured, config))


def spherical_covariance(point: np.ndarray, config: SensorConfig) -> np.ndarray:
    """First-order Cartesian covariance of a range/azimuth/elevation measurement."""

    azimuth, elevation = bearing_of(point)
    distance = float(np.linalg.norm(point))
    ca, sa = math.cos(azimuth), math.sin(azimuth)
    ce, se = math.cos(elevation), math.sin(elevation)
    jacobian = np.array(
        [
            [ce * ca, -distance * ce * sa, -distance * se * ca],
            [ce * sa, distance * ce * ca, -distance * se * sa],
            [se, 0.0, distance * ce],
        ]
    )
    spherical = np.diag(
        [
            (config.range_noise_fraction * distance) ** 2,
            config.bearing_noise_rad**2,
            config.bearing_noise_rad**2,
        ]
    )
    return jacobian @ spherical @ jacobian.T


class PositionVelocityKalman3D:
    """Constant-velocity Kalman filter with a known acceleration input."""

    def __init__(
        self,
        position: np.ndarray,
        position_covariance: np.ndarray,
        *,
        acceleration: np.ndarray,
        accel_std_mps2: float,
        initial_velocity_std_mps: float,
    ) -> None:
        self.state = np.concatenate([np.asarray(position, dtype=float), np.zeros(3)])
        self.covariance = np.zeros((6, 6))
        self.covariance[:3, :3] = position_covariance
        self.covariance[3:, 3:] = np.eye(3) * initial_velocity_std_mps**2
        self.acceleration = np.asarray(acceleration, dtype=float)
        self.accel_variance = accel_std_mps2**2

    def predict(self, dt: float) -> None:
        identity = np.eye(3)
        transition = np.eye(6)
        transition[:3, 3:] = identity * dt
        self.state = transition @ self.state
        self.state[:3] += 0.5 * self.acceleration * dt * dt
        self.state[3:] += self.acceleration * dt
        q = self.accel_variance
        process = np.zeros((6, 6))
        process[:3, :3] = identity * q * dt**4 / 4.0
        process[:3, 3:] = identity * q * dt**3 / 2.0
        process[3:, :3] = identity * q * dt**3 / 2.0
        process[3:, 3:] = identity * q * dt**2
        self.covariance = transition @ self.covariance @ transition.T + process

    def update(self, measured_position: np.ndarray, measurement_covariance: np.ndarray) -> None:
        innovation = measured_position - self.state[:3]
        innovation_covariance = self.covariance[:3, :3] + measurement_covariance
        gain = self.covariance[:, :3] @ np.linalg.inv(innovation_covariance)
        self.state = self.state + gain @ innovation
        selector = np.zeros((3, 6))
        selector[:, :3] = np.eye(3)
        correction = np.eye(6) - gain @ selector
        # Joseph form keeps the covariance symmetric and positive semi-definite.
        self.covariance = (
            correction @ self.covariance @ correction.T + gain @ measurement_covariance @ gain.T
        )

    @property
    def position(self) -> np.ndarray:
        return self.state[:3]

    @property
    def velocity(self) -> np.ndarray:
        return self.state[3:]

    def predicted_point(self, horizon_s: float) -> np.ndarray:
        return predict_point(self.position, self.velocity, self.acceleration, horizon_s)

    def predicted_position_covariance(self, horizon_s: float) -> np.ndarray:
        """Position covariance extrapolated ``horizon_s`` ahead (no process noise)."""

        p = self.covariance
        t = horizon_s
        return p[:3, :3] + t * (p[:3, 3:] + p[3:, :3]) + t * t * p[3:, 3:]
