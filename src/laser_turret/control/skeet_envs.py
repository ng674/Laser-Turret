"""Environments for the hierarchical light-beam turret experiment (docs/SKEET_PPO.md).

Simulation only. Someone tosses an object; Agent 1 (tracker) sends pan/tilt
velocity commands through the bounded fake plant, and Agent 2 (firing) decides
when to emit one short simulated light pulse, scored against the true toss.
Nothing in this module talks to hardware; the live turret (``laser_turret.turret``)
reuses the tracker; firing decisions remain simulation/preview only.

Safety behaviour kept from the repository rules: commands are clamped to the joint
and rate limits, a stale measurement (older than 150 ms) or a lost track forces
``HOLD`` regardless of the policy's action, and a lost track ends the episode.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Protocol

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..simulation.plant import TwoAxisPlant
from ..simulation.skeet import (
    BeamResult,
    PositionVelocityKalman3D,
    SkeetSensor,
    SkeetWorldConfig,
    TargetTrajectory,
    angular_radius_deg,
    bearing_of,
    resolve_beam,
    sample_trajectory,
    wrap_angle,
)
from .pid import BoundedPID, ControlMode, DesiredBearing, JointCommand

TRACKER_OBSERVATION_SIZE = 8
FIRING_OBSERVATION_SIZE = 6
HOLD_ACTION = 0
FIRE_ACTION = 1


@dataclass(frozen=True, slots=True)
class TrackerRewardWeights:
    """Agent 1 reward from the design. Aim error is in degrees (epsilon = 2 deg)."""

    on_target: float = 1.0
    aim_error: float = 0.5
    effort: float = 0.01
    jitter: float = 0.05
    low_confidence: float = 2.0
    epsilon_deg: float = 2.0
    low_confidence_threshold: float = 0.5


@dataclass(frozen=True, slots=True)
class FiringRewardValues:
    """Agent 2 reward from the design."""

    hit: float = 10.0
    miss: float = 5.0
    patient: float = 0.01
    hesitant: float = 0.1
    hesitant_after_steps: int = 10
    epsilon_deg: float = 2.0


@dataclass(frozen=True, slots=True)
class EpisodeConfig:
    world: SkeetWorldConfig = field(default_factory=SkeetWorldConfig)
    max_steps: int = 500
    acquisition_steps: int = 4
    """Steps the turret holds after release while the Kalman track converges."""
    lost_confidence: float = 0.3
    stale_after_s: float = 0.150
    joint_noise_rad: float = 0.001
    initial_aim_offset_rad: float = 0.05
    """The turret starts aimed near the release point, within this offset."""
    command_lifetime_s: float = 0.050
    on_target_epsilon_deg: float = 2.0
    """Threshold for the consecutive on-target counter (the design's epsilon)."""
    pan_limit_rad: float = math.radians(40.0)
    tilt_limit_rad: float = math.radians(25.0)
    """Symmetric travel about home; matches the bench-checked encoder envelope
    in hardware/bench/servo_roles.json (about +/-40 and +/-25 degrees)."""
    max_rate_rad_s: float = math.radians(50.0)
    max_accel_rad_s2: float = 6.0
    actuator_lag_s: float = 0.04
    tracking_time_s: float = 0.05
    """Provisional dynamics, roughly the bench's checked 70/50 deg/s peaks."""

    def __post_init__(self) -> None:
        if self.max_steps < 1 or self.acquisition_steps < 0:
            raise ValueError("max_steps must be positive and acquisition_steps non-negative")
        if not 0.0 <= self.lost_confidence <= 1.0:
            raise ValueError("lost_confidence must be in [0, 1]")
        if self.pan_limit_rad <= 0.0 or self.tilt_limit_rad <= 0.0:
            raise ValueError("joint limits must be positive")


def tracker_reward(
    aim_error_deg: np.ndarray,
    action: np.ndarray,
    previous_action: np.ndarray,
    confidence: float,
    weights: TrackerRewardWeights,
) -> float:
    error = float(np.linalg.norm(aim_error_deg))
    return float(
        weights.on_target * (error < weights.epsilon_deg)
        - weights.aim_error * error * error
        - weights.effort * float(np.dot(action, action))
        - weights.jitter * float(np.sum((action - previous_action) ** 2))
        - weights.low_confidence * (confidence < weights.low_confidence_threshold)
    )


def firing_reward(
    action: int,
    shot: BeamResult | None,
    aim_error_deg: float,
    on_target_steps: int,
    values: FiringRewardValues,
) -> float:
    if action == FIRE_ACTION:
        if shot is None:
            raise ValueError("a fire action needs a resolved shot")
        return values.hit if shot.hit else -values.miss
    if aim_error_deg > values.epsilon_deg:
        return values.patient
    if on_target_steps > values.hesitant_after_steps:
        return -values.hesitant
    return 0.0


def build_tracker_observation(
    aim_error_rad: Sequence[float],
    joint_rate_rad_s: Sequence[float],
    aim_rate_rad_s: Sequence[float],
    confidence: float,
    elapsed_s: float,
) -> np.ndarray:
    """Agent 1 observation, shared by the simulator and the live turret.

    [aim error pan, tilt (/0.05 rad), joint rate pan, tilt (rad/s), target angular
    velocity pan, tilt (rad/s), tracker confidence, time in flight (s)]. The target
    velocity is the pan/tilt rate of the aim point, the feed-forward a velocity
    controller needs; "time in flight" is the design's t_flight for a light beam.
    """

    return np.clip(
        np.array(
            [
                aim_error_rad[0] / 0.05,
                aim_error_rad[1] / 0.05,
                joint_rate_rad_s[0],
                joint_rate_rad_s[1],
                aim_rate_rad_s[0],
                aim_rate_rad_s[1],
                confidence,
                elapsed_s,
            ],
            dtype=np.float32,
        ),
        -10.0,
        10.0,
    )


def build_firing_observation(
    *,
    aim_error_norm_deg: float,
    error_rate_deg_s: float,
    confidence: float,
    on_target_steps: int,
    elapsed_s: float,
    prediction_std_m: float,
    hit_radius_m: float,
    hesitant_after_steps: int,
    epsilon_deg: float,
) -> np.ndarray:
    """Agent 2 observation, shared by the simulator and the live turret.

    [|aim error| / epsilon, |aim error rate| / 50 deg/s, confidence, on-target
    steps / N, time since last fire (one pulse per toss, so since the track
    started), prediction std / hit radius].
    """

    return np.clip(
        np.array(
            [
                aim_error_norm_deg / epsilon_deg,
                error_rate_deg_s / 50.0,
                confidence,
                on_target_steps / hesitant_after_steps,
                elapsed_s,
                prediction_std_m / hit_radius_m,
            ],
            dtype=np.float32,
        ),
        -10.0,
        10.0,
    )


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


class SkeetEpisode:
    """One toss: world, plant, delayed sensor, Kalman track, and the safety gate.

    The sensor reports where the object was ``latency_s`` ago, so the Kalman state
    describes that moment. The aim point is that estimate projected forward by the
    latency, i.e. the best guess of where the object is now.
    """

    def __init__(self, config: EpisodeConfig | None = None) -> None:
        self.config = config or EpisodeConfig()
        self.trajectory: TargetTrajectory | None = None

    # ----- lifecycle -------------------------------------------------------------
    def reset(self, seed: int) -> None:
        config = self.config
        world = config.world
        self.rng = np.random.default_rng(seed)
        self.trajectory = sample_trajectory(self.rng, world)
        self.latency_s = world.sensor.latency_s
        self.time_s = self.latency_s
        release = self.trajectory.position(0.0)
        pan, tilt = bearing_of(release)
        offset = config.initial_aim_offset_rad
        self.plant = TwoAxisPlant(
            pan_min_rad=-config.pan_limit_rad,
            pan_max_rad=config.pan_limit_rad,
            tilt_min_rad=-config.tilt_limit_rad,
            tilt_max_rad=config.tilt_limit_rad,
            max_rate_rad_s=config.max_rate_rad_s,
            max_accel_rad_s2=config.max_accel_rad_s2,
            actuator_lag_s=config.actuator_lag_s,
            tracking_time_s=config.tracking_time_s,
            seed=int(self.rng.integers(2**31 - 1)),
            observation_stddev_rad=config.joint_noise_rad,
            initial_pan_rad=_clamp(
                pan + self.rng.uniform(-offset, offset), -config.pan_limit_rad, config.pan_limit_rad
            ),
            initial_tilt_rad=_clamp(
                tilt + self.rng.uniform(-offset, offset),
                -config.tilt_limit_rad,
                config.tilt_limit_rad,
            ),
        )
        self.sensor = SkeetSensor(world.sensor, self.rng)
        first = self.sensor.observe(release, self.plant.pan_rad, self.plant.tilt_rad, force=True)
        assert first is not None
        self.kalman = PositionVelocityKalman3D(
            first.position,
            first.covariance,
            acceleration=world.modelled_acceleration,
            accel_std_mps2=world.kalman_accel_std_mps2,
            initial_velocity_std_mps=world.kalman_initial_velocity_std_mps,
        )
        self.confidence = 1.0
        self.last_measurement_s = self.time_s
        self.sequence = 0
        self.steps = 0
        self.hold_steps = 0
        self.on_target_steps = 0
        self.limit_contacts = 0
        self._previous_error_rad: np.ndarray | None = None
        self.error_rate_deg_s = 0.0
        self.aim_rate_rad_s = np.zeros(2)
        self._refresh()
        for _ in range(config.acquisition_steps):
            self._advance(self.hold_command())
            self._refresh()
        self._previous_error_rad = None
        self.error_rate_deg_s = 0.0
        self.on_target_steps = 0
        self.start_time_s = self.time_s

    # ----- state -----------------------------------------------------------------
    @property
    def stale(self) -> bool:
        return self.time_s - self.last_measurement_s > self.config.stale_after_s

    @property
    def lost(self) -> bool:
        return self.confidence < self.config.lost_confidence

    @property
    def landed(self) -> bool:
        assert self.trajectory is not None
        return float(self.trajectory.position(self.time_s)[2]) < self.config.world.ground_z_m

    @property
    def done(self) -> bool:
        return self.lost or self.landed

    @property
    def aim_error_deg(self) -> np.ndarray:
        return np.degrees(self.aim_error_rad)

    @property
    def aim_error_norm_deg(self) -> float:
        return float(np.linalg.norm(self.aim_error_deg))

    @property
    def elapsed_s(self) -> float:
        return self.time_s - self.start_time_s

    @property
    def target_angular_radius_deg(self) -> float:
        """The object's estimated angular radius at the aim point."""

        return angular_radius_deg(self.config.world.hit_radius_m, self.aim_point)

    def predicted_target_point(self, lead_s: float = 0.0) -> np.ndarray:
        """Estimated object position ``lead_s`` from now (latency compensated)."""

        return self.kalman.predicted_point(self.latency_s + lead_s)

    def _refresh(self) -> None:
        world = self.config.world
        self.measured_pan_rad, self.measured_tilt_rad = self.plant.measure()
        self.aim_point = self.predicted_target_point()
        self.aim_pan_rad, self.aim_tilt_rad = bearing_of(self.aim_point)
        next_pan, next_tilt = bearing_of(self.predicted_target_point(world.dt_s))
        self.aim_rate_rad_s = (
            np.array([wrap_angle(next_pan - self.aim_pan_rad), next_tilt - self.aim_tilt_rad])
            / world.dt_s
        )
        error = np.array(
            [
                wrap_angle(self.aim_pan_rad - self.measured_pan_rad),
                self.aim_tilt_rad - self.measured_tilt_rad,
            ]
        )
        if self._previous_error_rad is not None:
            self.error_rate_deg_s = float(
                np.linalg.norm(np.degrees(error - self._previous_error_rad)) / world.dt_s
            )
        self._previous_error_rad = error
        self.aim_error_rad = error
        if self.aim_error_norm_deg < self.config.on_target_epsilon_deg:
            self.on_target_steps += 1
        else:
            self.on_target_steps = 0
        covariance = self.kalman.predicted_position_covariance(self.latency_s)
        self.prediction_std_m = float(math.sqrt(max(np.trace(covariance), 0.0)))

    def true_aim_error_and_radius_deg(self) -> tuple[float, float]:
        """True aim error to the object now, and its angular radius (privileged;
        evaluation only)."""

        assert self.trajectory is not None
        point = self.trajectory.position(self.time_s)
        pan, tilt = bearing_of(point)
        error = math.degrees(
            math.hypot(wrap_angle(pan - self.plant.pan_rad), tilt - self.plant.tilt_rad)
        )
        return error, angular_radius_deg(self.config.world.hit_radius_m, point)

    def true_aim_error_deg(self) -> float:
        return self.true_aim_error_and_radius_deg()[0]

    # ----- commands --------------------------------------------------------------
    def _command(self, mode: ControlMode, pan_rad: float, tilt_rad: float) -> JointCommand:
        self.sequence += 1
        plant = self.plant
        return JointCommand(
            sequence=self.sequence,
            timestamp_s=self.time_s,
            expiry_s=self.time_s + self.config.command_lifetime_s,
            mode=mode,
            pan_rad=_clamp(pan_rad, plant.pan_min_rad, plant.pan_max_rad),
            tilt_rad=_clamp(tilt_rad, plant.tilt_min_rad, plant.tilt_max_rad),
        )

    def hold_command(self) -> JointCommand:
        return self._command(ControlMode.HOLD, self.measured_pan_rad, self.measured_tilt_rad)

    def velocity_command(self, action: np.ndarray) -> JointCommand:
        """Map a normalized pan/tilt velocity action to a bounded position command."""

        if self.stale or self.lost:
            return self.hold_command()
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        reach = self.plant.max_rate_rad_s * self.plant.tracking_time_s
        return self._command(
            ControlMode.ACTIVE,
            self.measured_pan_rad + float(action[0]) * reach,
            self.measured_tilt_rad + float(action[1]) * reach,
        )

    def pid_command(self, pid: BoundedPID, lead_s: float = 0.0) -> JointCommand:
        """Baseline: bounded PID toward the estimated object bearing.

        ``lead_s`` aims at the position predicted that far ahead, which offsets the
        plant's position-loop lag (the PID itself has no velocity feed-forward).
        """

        if lead_s:
            pan_rad, tilt_rad = bearing_of(self.predicted_target_point(lead_s))
        else:
            pan_rad, tilt_rad = self.aim_pan_rad, self.aim_tilt_rad
        bearing = DesiredBearing(
            timestamp_s=self.last_measurement_s,
            pan_rad=pan_rad,
            tilt_rad=tilt_rad,
            valid=not self.lost,
        )
        command = pid.update(bearing, self.measured_pan_rad, self.measured_tilt_rad, self.time_s)
        plant = self.plant
        return replace(
            command,
            pan_rad=_clamp(command.pan_rad, plant.pan_min_rad, plant.pan_max_rad),
            tilt_rad=_clamp(command.tilt_rad, plant.tilt_min_rad, plant.tilt_max_rad),
        )

    def _advance(self, command: JointCommand) -> ControlMode:
        assert self.trajectory is not None
        world = self.config.world
        state = self.plant.step(command, world.dt_s)
        self.time_s += world.dt_s
        self.kalman.predict(world.dt_s)
        seen = self.trajectory.position(self.time_s - self.latency_s)
        measurement = self.sensor.observe(seen, self.plant.pan_rad, self.plant.tilt_rad)
        if measurement is not None:
            self.kalman.update(measurement.position, measurement.covariance)
            self.last_measurement_s = self.time_s
        alpha = world.sensor.confidence_smoothing
        self.confidence = (1.0 - alpha) * self.confidence + alpha * float(measurement is not None)
        if state.pan_at_limit or state.tilt_at_limit:
            self.limit_contacts += 1
        return state.applied_mode

    def step(self, command: JointCommand) -> ControlMode:
        mode = self._advance(command)
        if mode is not ControlMode.ACTIVE:
            self.hold_steps += 1
        self.steps += 1
        self._refresh()
        return mode

    def fire(self) -> BeamResult:
        """Simulated light pulse along the turret's true aim, scored on the true toss."""

        assert self.trajectory is not None
        world = self.config.world
        return resolve_beam(
            self.trajectory,
            self.time_s,
            self.plant.pan_rad,
            self.plant.tilt_rad,
            world.hit_radius_m,
            world.pulse_s,
        )

    # ----- observations ----------------------------------------------------------
    def tracker_observation(self) -> np.ndarray:
        return build_tracker_observation(
            self.aim_error_rad,
            (self.plant.pan_rate_rad_s, self.plant.tilt_rate_rad_s),
            self.aim_rate_rad_s,
            self.confidence,
            self.elapsed_s,
        )

    def firing_observation(self, hesitant_after_steps: int, epsilon_deg: float) -> np.ndarray:
        return build_firing_observation(
            aim_error_norm_deg=self.aim_error_norm_deg,
            error_rate_deg_s=self.error_rate_deg_s,
            confidence=self.confidence,
            on_target_steps=self.on_target_steps,
            elapsed_s=self.elapsed_s,
            prediction_std_m=self.prediction_std_m,
            hit_radius_m=self.config.world.hit_radius_m,
            hesitant_after_steps=hesitant_after_steps,
            epsilon_deg=epsilon_deg,
        )


class TrackerController(Protocol):
    def reset(self) -> None: ...

    def command(self, episode: SkeetEpisode) -> JointCommand: ...


class PolicyTracker:
    """Agent 1 policy (observation -> normalized velocity action) as a controller."""

    def __init__(self, policy: Callable[[np.ndarray], np.ndarray]) -> None:
        self.policy = policy

    def reset(self) -> None:
        return None

    def command(self, episode: SkeetEpisode) -> JointCommand:
        return episode.velocity_command(self.policy(episode.tracker_observation()))


class PidTracker:
    """Deterministic baseline: bounded PID on the estimated object bearing,
    optionally aimed ``lead_s`` ahead to offset plant lag."""

    def __init__(self, lead_s: float = 0.0) -> None:
        if not math.isfinite(lead_s) or lead_s < 0.0:
            raise ValueError("lead_s must be finite and non-negative")
        self.lead_s = lead_s
        self.pid = BoundedPID()

    def reset(self) -> None:
        self.pid = BoundedPID()
        self.pid.set_mode(ControlMode.ACTIVE)

    def command(self, episode: SkeetEpisode) -> JointCommand:
        return episode.pid_command(self.pid, self.lead_s)


class SkeetTrackerEnv(gym.Env):
    """Agent 1: continuous pan/tilt velocity control toward the tossed object."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        config: EpisodeConfig | None = None,
        weights: TrackerRewardWeights | None = None,
    ) -> None:
        super().__init__()
        self.episode = SkeetEpisode(config)
        self.weights = weights or TrackerRewardWeights()
        self.observation_space = spaces.Box(
            -10.0, 10.0, shape=(TRACKER_OBSERVATION_SIZE,), dtype=np.float32
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._previous_action = np.zeros(2)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.episode.reset(int(self.np_random.integers(2**31 - 1)))
        self._previous_action = np.zeros(2)
        return self.episode.tracker_observation(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        episode = self.episode
        action = np.clip(np.asarray(action, dtype=float).reshape(2), -1.0, 1.0)
        mode = episode.step(episode.velocity_command(action))
        reward = tracker_reward(
            episode.aim_error_deg, action, self._previous_action, episode.confidence, self.weights
        )
        self._previous_action = action
        terminated = episode.done
        truncated = not terminated and episode.steps >= episode.config.max_steps
        info = {
            "mode": mode.value,
            "lost": episode.lost,
            "landed": episode.landed,
            "aim_error_deg": episode.aim_error_norm_deg,
        }
        return episode.tracker_observation(), reward, terminated, truncated, info


class SkeetFiringEnv(gym.Env):
    """Agent 2: hold or fire, with a fixed tracker steering the turret."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        tracker: TrackerController,
        config: EpisodeConfig | None = None,
        values: FiringRewardValues | None = None,
    ) -> None:
        super().__init__()
        self.episode = SkeetEpisode(config)
        self.tracker = tracker
        self.values = values or FiringRewardValues()
        self.observation_space = spaces.Box(
            -10.0, 10.0, shape=(FIRING_OBSERVATION_SIZE,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)

    def _observation(self) -> np.ndarray:
        return self.episode.firing_observation(
            self.values.hesitant_after_steps, self.values.epsilon_deg
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.episode.reset(int(self.np_random.integers(2**31 - 1)))
        self.tracker.reset()
        return self._observation(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        episode = self.episode
        action = int(action)
        if action not in (HOLD_ACTION, FIRE_ACTION):
            raise ValueError(f"invalid firing action {action}")
        if action == FIRE_ACTION:
            shot = episode.fire()
            reward = firing_reward(
                action, shot, episode.aim_error_norm_deg, episode.on_target_steps, self.values
            )
            info = {
                "outcome": "hit" if shot.hit else "miss",
                "miss_distance_m": shot.miss_distance_m,
            }
            return self._observation(), reward, True, False, info
        reward = firing_reward(
            action, None, episode.aim_error_norm_deg, episode.on_target_steps, self.values
        )
        episode.step(self.tracker.command(episode))
        terminated = episode.done
        truncated = not terminated and episode.steps >= episode.config.max_steps
        info: dict[str, Any] = {}
        if terminated or truncated:
            info["outcome"] = "lost" if episode.lost else "landed" if episode.landed else "horizon"
        return self._observation(), reward, terminated, truncated, info
