"""Live target state for the turret, built to match the simulator's features.

The Kalman filter runs on the camera's capture timeline. At decision time it is
projected forward to "now", which compensates the measured capture-to-decision
latency the same way the simulator compensates its fixed sensor latency. The
tracker and firing observations come from the same builder functions the agents
were trained with (``skeet_envs.build_*_observation``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..control.skeet_envs import EpisodeConfig, build_firing_observation, build_tracker_observation
from ..simulation.skeet import (
    PositionVelocityKalman3D,
    SkeetWorldConfig,
    angular_radius_deg,
    bearing_of,
    wrap_angle,
)
from .targets import TargetClass


@dataclass(frozen=True, slots=True)
class AimFeatures:
    aim_point_m: np.ndarray
    aim_pan_rad: float
    aim_tilt_rad: float
    aim_error_rad: np.ndarray
    aim_error_norm_deg: float
    aim_rate_rad_s: np.ndarray
    error_rate_deg_s: float
    on_target_steps: int
    elapsed_s: float
    prediction_std_m: float
    angular_radius_deg: float
    acquiring: bool


class LiveTargetTrack:
    def __init__(
        self,
        target: TargetClass,
        world: SkeetWorldConfig,
        episode: EpisodeConfig,
        *,
        point_m: np.ndarray,
        covariance: np.ndarray,
        capture_time_s: float,
        received_s: float | None = None,
    ) -> None:
        self.target = target
        self.world = world
        self.episode = episode
        self.kalman = PositionVelocityKalman3D(
            point_m,
            covariance,
            acceleration=world.modelled_acceleration,
            accel_std_mps2=world.kalman_accel_std_mps2,
            initial_velocity_std_mps=world.kalman_initial_velocity_std_mps,
        )
        self.kalman_time_s = capture_time_s
        self.last_measurement_s = capture_time_s
        self.last_received_s = capture_time_s if received_s is None else received_s
        self.confidence = 1.0
        self.frames = 0
        self.on_target_steps = 0
        self.started_s: float | None = None
        self.pulses = 0
        self._previous_error: np.ndarray | None = None
        self._previous_time: float | None = None

    @property
    def lost(self) -> bool:
        return self.confidence < self.episode.lost_confidence

    def stale(self, now_s: float) -> bool:
        """No measurement received for longer than the stale limit (150 ms)."""

        return (
            not math.isfinite(now_s)
            or now_s < self.last_received_s
            or now_s < self.last_measurement_s
            or now_s - self.last_measurement_s > self.episode.stale_after_s
        )

    def observe(
        self,
        point_m: np.ndarray | None,
        covariance: np.ndarray | None,
        capture_time_s: float,
        received_s: float | None = None,
    ) -> None:
        """One camera frame: a measurement, or ``None`` when the target was not seen.

        Call ``features`` once per control step after this (it advances counters).
        """

        alpha = self.world.sensor.confidence_smoothing
        received = capture_time_s if received_s is None else received_s
        if (
            not all(math.isfinite(v) for v in (capture_time_s, received))
            or capture_time_s > received
            or capture_time_s <= self.last_measurement_s
        ):
            raise ValueError("target timestamps must advance and capture cannot be in the future")
        if point_m is not None and (
            not np.isfinite(point_m).all()
            or covariance is None
            or not np.isfinite(covariance).all()
        ):
            raise ValueError("target observation must be finite")
        self.confidence = (1.0 - alpha) * self.confidence + alpha * float(point_m is not None)
        self.frames += 1
        if point_m is None or covariance is None:
            return
        dt = capture_time_s - self.kalman_time_s
        if dt > 0.0:
            self.kalman.predict(dt)
            self.kalman_time_s = capture_time_s
        self.kalman.update(point_m, covariance)
        self.last_measurement_s = capture_time_s
        self.last_received_s = capture_time_s if received_s is None else received_s

    def predicted_point(self, time_s: float) -> np.ndarray:
        return self.kalman.predicted_point(time_s - self.kalman_time_s)

    def features(self, now_s: float, pan_rad: float, tilt_rad: float) -> AimFeatures:
        """Aim error and the agents' inputs at decision time ``now_s``."""

        dt = self.world.dt_s
        aim_point = self.predicted_point(now_s)
        aim_pan, aim_tilt = bearing_of(aim_point)
        next_pan, next_tilt = bearing_of(self.predicted_point(now_s + dt))
        aim_rate = np.array([wrap_angle(next_pan - aim_pan), next_tilt - aim_tilt]) / dt
        error = np.array([wrap_angle(aim_pan - pan_rad), aim_tilt - tilt_rad])
        error_norm_deg = math.degrees(float(np.linalg.norm(error)))
        acquiring = self.frames <= self.episode.acquisition_steps
        if acquiring:
            self.started_s = None
            self._previous_error = None
            self.on_target_steps = 0
        elif self.started_s is None:
            self.started_s = now_s
        error_rate = 0.0
        if self._previous_error is not None and self._previous_time is not None:
            elapsed = max(now_s - self._previous_time, 1e-3)
            error_rate = math.degrees(float(np.linalg.norm(error - self._previous_error))) / elapsed
        if not acquiring:
            self._previous_error, self._previous_time = error, now_s
            if error_norm_deg < self.episode.on_target_epsilon_deg:
                self.on_target_steps += 1
            else:
                self.on_target_steps = 0
        horizon = max(now_s - self.kalman_time_s, 0.0)
        covariance = self.kalman.predicted_position_covariance(horizon)
        return AimFeatures(
            aim_point_m=aim_point,
            aim_pan_rad=aim_pan,
            aim_tilt_rad=aim_tilt,
            aim_error_rad=error,
            aim_error_norm_deg=error_norm_deg,
            aim_rate_rad_s=aim_rate,
            error_rate_deg_s=error_rate,
            on_target_steps=self.on_target_steps,
            elapsed_s=0.0 if self.started_s is None else now_s - self.started_s,
            prediction_std_m=float(math.sqrt(max(float(np.trace(covariance)), 0.0))),
            angular_radius_deg=angular_radius_deg(self.target.diameter_m / 2.0, aim_point),
            acquiring=acquiring,
        )

    def tracker_observation(
        self, features: AimFeatures, joint_rate_rad_s: tuple[float, float]
    ) -> np.ndarray:
        return build_tracker_observation(
            features.aim_error_rad,
            joint_rate_rad_s,
            features.aim_rate_rad_s,
            self.confidence,
            features.elapsed_s,
        )

    def firing_observation(
        self, features: AimFeatures, *, hesitant_after_steps: int, epsilon_deg: float
    ) -> np.ndarray:
        return build_firing_observation(
            aim_error_norm_deg=features.aim_error_norm_deg,
            error_rate_deg_s=features.error_rate_deg_s,
            confidence=self.confidence,
            on_target_steps=features.on_target_steps,
            elapsed_s=features.elapsed_s,
            prediction_std_m=features.prediction_std_m,
            # The agent learned sigma relative to the training target's radius.
            hit_radius_m=self.world.hit_radius_m,
            hesitant_after_steps=hesitant_after_steps,
            epsilon_deg=epsilon_deg,
        )
