"""Trained agents and baselines as live turret controllers.

A policy bundle is a training run directory (or its copy under models/): the two
PPO checkpoints plus the training config, so that live action scaling, lead, and
thresholds match what the agents learned. The default live structure is the
hierarchical design: Agent 1 (tracker PPO) steers, Agent 2 (firing PPO) decides
when to pulse. PID and the fire rule are kept as baselines.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..control.pid import BoundedPID, ControlMode, DesiredBearing
from ..control.ppo import ActorCritic, load_policy
from ..control.skeet_train import ExperimentConfig, load_config
from ..simulation.skeet import bearing_of
from .config import FIRINGS, TRACKERS
from .track import AimFeatures, LiveTargetTrack


@dataclass(frozen=True, slots=True)
class PolicyBundle:
    directory: Path
    experiment: ExperimentConfig
    tracker: ActorCritic
    firing: ActorCritic
    pid_lead_s: float
    rule_consecutive: int

    @property
    def action_reach_rad(self) -> float:
        """Joint offset commanded by a full-scale tracker action (as in training)."""

        episode = self.experiment.episode
        return episode.max_rate_rad_s * episode.tracking_time_s


def load_policy_bundle(directory: Path) -> PolicyBundle:
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema") != "laser_turret.policy_bundle/v1":
            raise ValueError("unsupported policy bundle manifest")
        for name in ("tracker.pt", "firing.pt", "config.toml", "run.json"):
            actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
            if manifest.get("sha256", {}).get(name) != actual:
                raise ValueError(f"policy bundle checksum mismatch: {name}")
    missing = [
        name
        for name in ("tracker.pt", "firing.pt", "config.toml")
        if not (directory / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{directory} is missing {missing}; train with laser-turret-skeet-ppo"
        )
    run_path = directory / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.is_file() else {}
    tracker, _ = load_policy(directory / "tracker.pt")
    firing, _ = load_policy(directory / "firing.pt")
    if not tracker.continuous or tracker.action_size != 2 or tracker.observation_size != 8:
        raise ValueError("tracker.pt is not an Agent 1 policy (8 inputs, 2 continuous actions)")
    if firing.continuous or firing.action_count != 2 or firing.observation_size != 6:
        raise ValueError("firing.pt is not an Agent 2 policy (6 inputs, hold/fire)")
    return PolicyBundle(
        directory=directory,
        experiment=load_config(directory / "config.toml"),
        tracker=tracker,
        firing=firing,
        pid_lead_s=float(run.get("pid_lead_s", 0.0)),
        rule_consecutive=int(run.get("rule_consecutive", 1)),
    )


class LiveTracker:
    """Agent 1 (PPO) or the lead-compensated PID: returns a joint target."""

    def __init__(self, kind: str, bundle: PolicyBundle, limits: tuple[tuple[float, float], ...]):
        if kind not in TRACKERS:
            raise ValueError(f"tracker must be one of {TRACKERS}")
        self.kind = kind
        self.bundle = bundle
        self.limits = limits
        self.pid: BoundedPID | None = None
        self.reset()

    def reset(self) -> None:
        if self.kind == "pid":
            (pan_min, pan_max), (tilt_min, tilt_max) = self.limits
            episode = self.bundle.experiment.episode
            self.pid = BoundedPID(
                pan_min_rad=pan_min,
                pan_max_rad=pan_max,
                tilt_min_rad=tilt_min,
                tilt_max_rad=tilt_max,
                max_rate_rad_s=episode.max_rate_rad_s,
                stale_after_s=episode.stale_after_s,
            )
            self.pid.set_mode(ControlMode.ACTIVE)

    def target(
        self,
        track: LiveTargetTrack,
        features: AimFeatures,
        pan_rad: float,
        tilt_rad: float,
        joint_rate_rad_s: tuple[float, float],
        now_s: float,
    ) -> tuple[float, float]:
        if self.kind == "ppo":
            action = np.clip(
                np.asarray(
                    self.bundle.tracker.act(track.tracker_observation(features, joint_rate_rad_s))
                ),
                -1.0,
                1.0,
            )
            if action.shape != (2,) or not np.isfinite(action).all():
                raise ValueError("PPO returned a nonfinite or malformed tracking action")
            reach = self.bundle.action_reach_rad
            return pan_rad + float(action[0]) * reach, tilt_rad + float(action[1]) * reach
        assert self.pid is not None
        pan, tilt = bearing_of(track.predicted_point(now_s + self.bundle.pid_lead_s))
        command = self.pid.update(
            DesiredBearing(track.last_measurement_s, pan, tilt, valid=not track.lost),
            pan_rad,
            tilt_rad,
            now_s,
        )
        if command.mode is not ControlMode.ACTIVE:
            return pan_rad, tilt_rad
        return command.pan_rad, command.tilt_rad


class LiveFiring:
    """Agent 2 (PPO) or the fire rule: proposes a pulse; the fire gate disposes."""

    def __init__(self, kind: str, bundle: PolicyBundle) -> None:
        if kind not in FIRINGS:
            raise ValueError(f"firing must be one of {FIRINGS}")
        self.kind = kind
        self.bundle = bundle
        self._count = 0

    def reset(self) -> None:
        self._count = 0

    def wants_to_fire(self, track: LiveTargetTrack, features: AimFeatures) -> bool:
        if features.acquiring:
            self._count = 0
            return False
        if self.kind == "ppo":
            values = self.bundle.experiment.firing_reward
            observation = track.firing_observation(
                features,
                hesitant_after_steps=values.hesitant_after_steps,
                epsilon_deg=values.epsilon_deg,
            )
            return int(self.bundle.firing.act(observation)) == 1
        inside = features.aim_error_norm_deg < features.angular_radius_deg
        self._count = self._count + 1 if inside else 0
        return self._count >= self.bundle.rule_consecutive
