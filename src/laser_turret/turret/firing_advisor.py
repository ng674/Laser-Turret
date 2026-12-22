"""Read-only PPO firing advice. No ports, motors or optical commands belong here."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..control.skeet_envs import build_firing_observation
from .policies import load_policy_bundle


@dataclass(frozen=True)
class FiringAdvice:
    action: str
    probability_fire: float
    observation: tuple[float, ...]
    error_rate_deg_s: float


class PPOFiringAdvisor:
    """Use the unchanged simulation checkpoint, preserving its six input meanings."""

    def __init__(self, directory: Path):
        self.bundle = load_policy_bundle(directory)
        self.policy_sha256 = hashlib.sha256((directory / "firing.pt").read_bytes()).hexdigest()
        self.reset()

    def reset(self):
        self.started_s = None
        self.previous_time_s = None
        self.previous_error = None
        self.aligned_since_s = None

    def observe(self, error_rad, confidence, now_s, uncertainty_m):
        error = np.asarray(error_rad, dtype=float)
        if (
            error.shape != (2,)
            or not np.isfinite(error).all()
            or not all(math.isfinite(v) for v in (confidence, now_s, uncertainty_m))
            or not 0 <= confidence <= 1
            or uncertainty_m < 0
            or (self.previous_time_s is not None and now_s <= self.previous_time_s)
        ):
            self.reset()
            raise ValueError("invalid firing-advisor observation")
        if self.started_s is None:
            self.started_s = now_s
        rate = 0.0
        if self.previous_error is not None:
            rate = math.degrees(float(np.linalg.norm(error - self.previous_error))) / (
                now_s - self.previous_time_s
            )
        values = self.bundle.experiment.firing_reward
        norm_deg = math.degrees(float(np.linalg.norm(error)))
        if norm_deg < self.bundle.experiment.episode.on_target_epsilon_deg:
            if self.aligned_since_s is None:
                self.aligned_since_s = now_s
        else:
            self.aligned_since_s = None
        # Express dwell in the checkpoint's 30 Hz timebase, not host frame count.
        steps = (
            0
            if self.aligned_since_s is None
            else int((now_s - self.aligned_since_s) / self.bundle.experiment.episode.world.dt_s)
        )
        observation = build_firing_observation(
            aim_error_norm_deg=norm_deg,
            error_rate_deg_s=rate,
            confidence=confidence,
            on_target_steps=steps,
            elapsed_s=now_s - self.started_s,
            prediction_std_m=uncertainty_m,
            hit_radius_m=self.bundle.experiment.episode.world.hit_radius_m,
            hesitant_after_steps=values.hesitant_after_steps,
            epsilon_deg=values.epsilon_deg,
        )
        with torch.no_grad():
            distribution = self.bundle.firing.distribution(
                torch.as_tensor(observation).unsqueeze(0)
            )
            probability = float(distribution.probs[0, 1])
            action = int(distribution.probs.argmax(-1).item())
        if not math.isfinite(probability):
            raise ValueError("nonfinite PPO firing probability")
        self.previous_error = error.copy()
        self.previous_time_s = now_s
        return FiringAdvice(
            "FIRE" if action else "WAIT", probability, tuple(float(v) for v in observation), rate
        )
