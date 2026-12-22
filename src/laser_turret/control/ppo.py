"""Compact PPO (clipped surrogate objective with GAE) in PyTorch.

Written for the skeet experiment's two small agents instead of adding a
stable-baselines3 dependency. Supports one Box action space (diagonal Gaussian)
or one Discrete action space (categorical) on a single Gymnasium environment.
Training runs on the CPU; the networks are tiny and the environment is Python.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal


@dataclass(frozen=True, slots=True)
class PPOConfig:
    total_steps: int = 200_000
    rollout_steps: int = 2048
    epochs: int = 10
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    learning_rate: float = 3e-4
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_sizes: tuple[int, ...] = (64, 64)
    initial_log_std: float = -0.5
    normalize_rewards: bool = True
    seed: int = 530

    def __post_init__(self) -> None:
        values = (
            self.gamma,
            self.gae_lambda,
            self.clip_range,
            self.learning_rate,
            self.entropy_coef,
            self.value_coef,
            self.max_grad_norm,
            self.initial_log_std,
        )
        if not all(math.isfinite(v) for v in values):
            raise ValueError("PPO parameters must be finite")
        if not self.hidden_sizes or any(not isinstance(v, int) or v < 1 for v in self.hidden_sizes):
            raise ValueError("hidden layer sizes must be positive integers")
        if self.total_steps < 1 or self.rollout_steps < 1 or self.epochs < 1:
            raise ValueError("total_steps, rollout_steps, and epochs must be positive")
        if not 1 <= self.minibatch_size <= self.rollout_steps:
            raise ValueError("minibatch_size must be in [1, rollout_steps]")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gamma must be in (0, 1] and gae_lambda in [0, 1]")
        if self.clip_range <= 0.0 or self.learning_rate <= 0.0:
            raise ValueError("clip_range and learning_rate must be positive")


def _mlp(inputs: int, hidden_sizes: tuple[int, ...]) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    width = inputs
    for size in hidden_sizes:
        linear = nn.Linear(width, size)
        nn.init.orthogonal_(linear.weight, math.sqrt(2.0))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        width = size
    return nn.Sequential(*layers), width


class ActorCritic(nn.Module):
    """Separate policy and value MLPs."""

    def __init__(
        self,
        observation_size: int,
        *,
        action_size: int | None = None,
        action_count: int | None = None,
        hidden_sizes: tuple[int, ...] = (64, 64),
        initial_log_std: float = -0.5,
    ) -> None:
        super().__init__()
        if (action_size is None) == (action_count is None):
            raise ValueError("give exactly one of action_size (Box) or action_count (Discrete)")
        self.observation_size = observation_size
        self.action_size = action_size
        self.action_count = action_count
        self.hidden_sizes = tuple(hidden_sizes)
        self.policy_body, width = _mlp(observation_size, self.hidden_sizes)
        head = nn.Linear(width, action_size if action_size is not None else action_count)
        nn.init.orthogonal_(head.weight, 0.01)
        nn.init.zeros_(head.bias)
        self.policy_head = head
        value_body, value_width = _mlp(observation_size, self.hidden_sizes)
        value_head = nn.Linear(value_width, 1)
        nn.init.orthogonal_(value_head.weight, 1.0)
        nn.init.zeros_(value_head.bias)
        self.value_net = nn.Sequential(value_body, value_head)
        if action_size is not None:
            self.log_std = nn.Parameter(torch.full((action_size,), float(initial_log_std)))

    @property
    def continuous(self) -> bool:
        return self.action_size is not None

    def distribution(self, observations: torch.Tensor) -> Normal | Categorical:
        output = self.policy_head(self.policy_body(observations))
        if self.continuous:
            return Normal(output, self.log_std.exp().expand_as(output))
        return Categorical(logits=output)

    def log_prob(self, distribution: Normal | Categorical, actions: torch.Tensor) -> torch.Tensor:
        log_prob = distribution.log_prob(actions)
        return log_prob.sum(-1) if self.continuous else log_prob

    def entropy(self, distribution: Normal | Categorical) -> torch.Tensor:
        entropy = distribution.entropy()
        return entropy.sum(-1) if self.continuous else entropy

    def value(self, observations: torch.Tensor) -> torch.Tensor:
        return self.value_net(observations).squeeze(-1)

    @torch.no_grad()
    def act(self, observation: np.ndarray, *, deterministic: bool = True) -> np.ndarray | int:
        tensor = torch.as_tensor(np.asarray(observation, dtype=np.float32)).unsqueeze(0)
        distribution = self.distribution(tensor)
        if self.continuous:
            action = distribution.mean if deterministic else distribution.sample()
            return action.squeeze(0).numpy()
        action = distribution.probs.argmax(-1) if deterministic else distribution.sample()
        return int(action.item())

    def spec(self) -> dict[str, Any]:
        return {
            "observation_size": self.observation_size,
            "action_size": self.action_size,
            "action_count": self.action_count,
            "hidden_sizes": list(self.hidden_sizes),
        }


class RunningMeanStd:
    """Streaming variance (parallel algorithm) for return-based reward scaling."""

    def __init__(self) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return
        batch_mean, batch_var, batch_count = float(values.mean()), float(values.var()), values.size
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        self.var = (
            self.var * self.count
            + batch_var * batch_count
            + delta**2 * self.count * batch_count / total
        ) / total
        self.count = total


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    episode_ends: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimates and value targets.

    ``next_values[t]`` is V(s_{t+1}): zero after termination, the value of the
    final observation after truncation, otherwise the next state's value.
    ``episode_ends[t]`` stops the advantage recursion at episode boundaries.
    """

    advantages = np.zeros_like(rewards, dtype=float)
    running = 0.0
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + gamma * next_values[index] - values[index]
        running = delta + gamma * gae_lambda * (0.0 if episode_ends[index] else 1.0) * running
        advantages[index] = running
    return advantages, advantages + values


def _to_env_action(model: ActorCritic, action: torch.Tensor) -> np.ndarray | int:
    return action.squeeze(0).numpy() if model.continuous else int(action.item())


def train_ppo(
    env: gym.Env,
    config: PPOConfig,
    *,
    log: Callable[[dict[str, float]], None] | None = None,
) -> tuple[ActorCritic, list[dict[str, float]]]:
    torch.manual_seed(config.seed)
    observation_size = int(np.prod(env.observation_space.shape))
    if isinstance(env.action_space, gym.spaces.Box):
        model = ActorCritic(
            observation_size,
            action_size=int(np.prod(env.action_space.shape)),
            hidden_sizes=config.hidden_sizes,
            initial_log_std=config.initial_log_std,
        )
    elif isinstance(env.action_space, gym.spaces.Discrete):
        model = ActorCritic(
            observation_size,
            action_count=int(env.action_space.n),
            hidden_sizes=config.hidden_sizes,
        )
    else:
        raise TypeError(f"unsupported action space {env.action_space}")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)

    reward_scale = RunningMeanStd()
    discounted_return = 0.0
    observation, _ = env.reset(seed=config.seed)
    episode_return, episode_length = 0.0, 0
    history: list[dict[str, float]] = []
    steps_done = 0
    size = config.rollout_steps
    while steps_done < config.total_steps:
        observations = np.zeros((size, observation_size), dtype=np.float32)
        actions: list[torch.Tensor] = []
        log_probs = np.zeros(size)
        values = np.zeros(size)
        rewards = np.zeros(size)
        next_values = np.full(size, np.nan)
        ends = np.zeros(size, dtype=bool)
        raw_returns: list[float] = []
        lengths: list[int] = []
        for index in range(size):
            tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                distribution = model.distribution(tensor)
                action = distribution.sample()
                log_probs[index] = float(model.log_prob(distribution, action))
                values[index] = float(model.value(tensor))
            next_observation, reward, terminated, truncated, _ = env.step(
                _to_env_action(model, action)
            )
            observations[index] = observation
            actions.append(action.squeeze(0))
            episode_return += float(reward)
            episode_length += 1
            if config.normalize_rewards:
                discounted_return = discounted_return * config.gamma + float(reward)
                reward_scale.update(np.array([discounted_return]))
                reward = float(reward) / math.sqrt(reward_scale.var + 1e-8)
            rewards[index] = reward
            if terminated or truncated:
                ends[index] = True
                if terminated:
                    next_values[index] = 0.0
                else:
                    with torch.no_grad():
                        final = torch.as_tensor(next_observation, dtype=torch.float32)
                        next_values[index] = float(model.value(final.unsqueeze(0)))
                raw_returns.append(episode_return)
                lengths.append(episode_length)
                episode_return, episode_length, discounted_return = 0.0, 0, 0.0
                observation, _ = env.reset()
            else:
                observation = next_observation
        with torch.no_grad():
            last_value = float(
                model.value(torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0))
            )
        for index in range(size):
            if not ends[index]:
                next_values[index] = values[index + 1] if index + 1 < size else last_value
        advantages, returns = compute_gae(
            rewards, values, next_values, ends, config.gamma, config.gae_lambda
        )
        steps_done += size

        batch_observations = torch.as_tensor(observations)
        batch_actions = torch.stack(actions)
        batch_log_probs = torch.as_tensor(log_probs, dtype=torch.float32)
        batch_advantages = torch.as_tensor(advantages, dtype=torch.float32)
        batch_returns = torch.as_tensor(returns, dtype=torch.float32)
        statistics: dict[str, list[float]] = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
        }
        for _ in range(config.epochs):
            order = torch.randperm(size)
            for start in range(0, size, config.minibatch_size):
                batch = order[start : start + config.minibatch_size]
                distribution = model.distribution(batch_observations[batch])
                new_log_probs = model.log_prob(distribution, batch_actions[batch])
                entropy = model.entropy(distribution).mean()
                ratio = torch.exp(new_log_probs - batch_log_probs[batch])
                advantage = batch_advantages[batch]
                if advantage.numel() > 1:
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                surrogate = torch.min(
                    ratio * advantage,
                    torch.clamp(ratio, 1.0 - config.clip_range, 1.0 + config.clip_range)
                    * advantage,
                )
                policy_loss = -surrogate.mean()
                value_loss = (
                    0.5
                    * (batch_returns[batch] - model.value(batch_observations[batch])).pow(2).mean()
                )
                loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                with torch.no_grad():
                    statistics["policy_loss"].append(float(policy_loss))
                    statistics["value_loss"].append(float(value_loss))
                    statistics["entropy"].append(float(entropy))
                    statistics["approx_kl"].append(
                        float((batch_log_probs[batch] - new_log_probs).mean())
                    )
                    statistics["clip_fraction"].append(
                        float(((ratio - 1.0).abs() > config.clip_range).float().mean())
                    )
        record = {
            "steps": float(steps_done),
            "episodes": float(len(raw_returns)),
            "mean_return": float(np.mean(raw_returns)) if raw_returns else float("nan"),
            "mean_length": float(np.mean(lengths)) if lengths else float("nan"),
            **{name: float(np.mean(values_)) for name, values_ in statistics.items()},
        }
        history.append(record)
        if log is not None:
            log(record)
    return model, history


def save_policy(path: Path, model: ActorCritic, metadata: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"spec": model.spec(), "state_dict": model.state_dict(), "metadata": metadata or {}}, path
    )


def load_policy(path: Path) -> tuple[ActorCritic, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or not {"spec", "state_dict", "metadata"} <= checkpoint.keys()
    ):
        raise ValueError("unrecognized PPO checkpoint schema")
    if not all(torch.isfinite(value).all() for value in checkpoint["state_dict"].values()):
        raise ValueError("checkpoint contains nonfinite weights")
    spec = checkpoint["spec"]
    model = ActorCritic(
        spec["observation_size"],
        action_size=spec["action_size"],
        action_count=spec["action_count"],
        hidden_sizes=tuple(spec["hidden_sizes"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["metadata"]


def config_dict(config: PPOConfig) -> dict[str, Any]:
    data = asdict(config)
    data["hidden_sizes"] = list(config.hidden_sizes)
    return data
