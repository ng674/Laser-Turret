"""Staged training and evaluation for the hierarchical light-beam turret experiment.

Stage 0 tunes the PID baseline's lead time on tuning tosses. Stage 1 trains
Agent 1 (tracker) on ``SkeetTrackerEnv``. Stage 2 freezes it and trains Agent 2
(firing) on ``SkeetFiringEnv``. Evaluation replays held-out tosses and compares the
learned agents with deterministic baselines: bounded PID tracking of the estimated
object position (plain and lead-compensated), and a rule that fires once the
estimated aim error stays inside the object's angular radius. Training is pure
simulation: each light pulse is scored against the simulated toss. The trained
policies can then be loaded by the live turret (docs/LIVE_TURRET.md).

    laser-turret-skeet-ppo train [--config config/skeet_ppo.toml] [--output DIR]
    laser-turret-skeet-ppo evaluate --run DIR [--episodes N]

A run directory holds config.toml (copy), run.json, tracker.pt, firing.pt,
training_history.json, and evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from ..simulation.skeet import LaunchConfig, SensorConfig, SkeetWorldConfig
from .ppo import ActorCritic, PPOConfig, config_dict, load_policy, save_policy, train_ppo
from .skeet_envs import (
    FIRE_ACTION,
    HOLD_ACTION,
    EpisodeConfig,
    FiringRewardValues,
    PidTracker,
    PolicyTracker,
    SkeetEpisode,
    SkeetFiringEnv,
    SkeetTrackerEnv,
    TrackerController,
    TrackerRewardWeights,
)

RUN_SCHEMA = "laser_turret.skeet_ppo.run/v1"
DEFAULT_CONFIG = Path("config/skeet_ppo.toml")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    tracker_reward: TrackerRewardWeights = field(default_factory=TrackerRewardWeights)
    firing_reward: FiringRewardValues = field(default_factory=FiringRewardValues)
    tracker_ppo: PPOConfig = field(default_factory=lambda: PPOConfig(total_steps=300_000))
    firing_ppo: PPOConfig = field(
        default_factory=lambda: PPOConfig(total_steps=150_000, entropy_coef=0.01, seed=531)
    )
    evaluation_episodes: int = 300
    evaluation_seed: int = 10_530
    rule_consecutive_candidates: tuple[int, ...] = (1, 2, 3)
    pid_lead_candidates_s: tuple[float, ...] = tuple(round(0.02 * i, 2) for i in range(16))
    tuning_episodes: int = 100
    tuning_seed: int = 20_530

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tracker_ppo"] = config_dict(self.tracker_ppo)
        data["firing_ppo"] = config_dict(self.firing_ppo)
        return data


# ----- configuration loading -----------------------------------------------------
def _build(cls: type, table: dict[str, Any], name: str) -> Any:
    known = {item.name: item for item in fields(cls)}
    unknown = set(table) - set(known)
    if unknown:
        raise ValueError(f"unknown keys in [{name}]: {sorted(unknown)}")
    defaults = cls()
    values: dict[str, Any] = {}
    for key, value in table.items():
        default = getattr(defaults, key)
        values[key] = tuple(value) if isinstance(default, tuple) else value
    return replace(defaults, **values)


def load_config(path: Path) -> ExperimentConfig:
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    sections = {
        "world",
        "launch",
        "sensor",
        "episode",
        "tracker_reward",
        "firing_reward",
        "tracker_ppo",
        "firing_ppo",
        "evaluation",
    }
    unknown = set(data) - sections
    if unknown:
        raise ValueError(f"unknown sections in {path}: {sorted(unknown)}")
    world = _build(SkeetWorldConfig, data.get("world", {}), "world")
    world = replace(
        world,
        launch=_build(LaunchConfig, data.get("launch", {}), "launch"),
        sensor=_build(SensorConfig, data.get("sensor", {}), "sensor"),
    )
    episode = replace(_build(EpisodeConfig, data.get("episode", {}), "episode"), world=world)
    defaults = ExperimentConfig()
    evaluation = data.get("evaluation", {})
    allowed = {
        "episodes",
        "seed",
        "rule_consecutive_candidates",
        "pid_lead_candidates_s",
        "tuning_episodes",
        "tuning_seed",
    }
    unknown_evaluation = set(evaluation) - allowed
    if unknown_evaluation:
        raise ValueError(f"unknown keys in [evaluation]: {sorted(unknown_evaluation)}")
    return ExperimentConfig(
        episode=episode,
        tracker_reward=_build(
            TrackerRewardWeights, data.get("tracker_reward", {}), "tracker_reward"
        ),
        firing_reward=_build(FiringRewardValues, data.get("firing_reward", {}), "firing_reward"),
        tracker_ppo=replace(
            defaults.tracker_ppo, **_tuples(data.get("tracker_ppo", {}), "tracker_ppo")
        ),
        firing_ppo=replace(
            defaults.firing_ppo, **_tuples(data.get("firing_ppo", {}), "firing_ppo")
        ),
        evaluation_episodes=int(evaluation.get("episodes", defaults.evaluation_episodes)),
        evaluation_seed=int(evaluation.get("seed", defaults.evaluation_seed)),
        rule_consecutive_candidates=tuple(
            int(value)
            for value in evaluation.get(
                "rule_consecutive_candidates", defaults.rule_consecutive_candidates
            )
        ),
        pid_lead_candidates_s=tuple(
            float(value)
            for value in evaluation.get("pid_lead_candidates_s", defaults.pid_lead_candidates_s)
        ),
        tuning_episodes=int(evaluation.get("tuning_episodes", defaults.tuning_episodes)),
        tuning_seed=int(evaluation.get("tuning_seed", defaults.tuning_seed)),
    )


def _tuples(table: dict[str, Any], name: str) -> dict[str, Any]:
    known = {item.name for item in fields(PPOConfig)}
    unknown = set(table) - known
    if unknown:
        raise ValueError(f"unknown keys in [{name}]: {sorted(unknown)}")
    return {key: tuple(value) if isinstance(value, list) else value for key, value in table.items()}


# ----- controllers ---------------------------------------------------------------
class FiringController(Protocol):
    def reset(self) -> None: ...

    def decide(self, episode: SkeetEpisode) -> int: ...


class PolicyFiring:
    def __init__(self, model: ActorCritic, values: FiringRewardValues) -> None:
        self.model = model
        self.values = values

    def reset(self) -> None:
        return None

    def decide(self, episode: SkeetEpisode) -> int:
        observation = episode.firing_observation(
            self.values.hesitant_after_steps, self.values.epsilon_deg
        )
        return int(self.model.act(observation, deterministic=True))


class RuleFiring:
    """Baseline: fire after ``consecutive`` fresh steps with the estimated aim error
    inside the object's estimated angular radius."""

    def __init__(self, consecutive: int = 1) -> None:
        if consecutive < 1:
            raise ValueError("consecutive must be positive")
        self.consecutive = consecutive
        self._count = 0

    def reset(self) -> None:
        self._count = 0

    def decide(self, episode: SkeetEpisode) -> int:
        ready = (
            episode.aim_error_norm_deg < episode.target_angular_radius_deg
            and not episode.stale
            and not episode.lost
        )
        self._count = self._count + 1 if ready else 0
        return FIRE_ACTION if self._count >= self.consecutive else HOLD_ACTION


class NeverFire:
    def reset(self) -> None:
        return None

    def decide(self, episode: SkeetEpisode) -> int:
        return HOLD_ACTION


def policy_function(model: ActorCritic) -> Callable[[np.ndarray], np.ndarray]:
    return lambda observation: np.asarray(model.act(observation, deterministic=True))


# ----- evaluation ----------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class EngagementResult:
    outcome: str
    steps: int
    fire_time_s: float | None
    miss_distance_m: float | None
    true_aim_error_at_fire_deg: float | None
    true_errors_deg: tuple[float, ...]
    inside_radius_steps: int
    hold_steps: int
    limit_contacts: int


def run_engagement(
    episode: SkeetEpisode,
    tracker: TrackerController,
    firing: FiringController,
    seed: int,
) -> EngagementResult:
    """One launch, with the same decide-then-step order as ``SkeetFiringEnv``."""

    episode.reset(seed)
    tracker.reset()
    firing.reset()
    errors: list[float] = []
    inside = 0
    while True:
        error, radius = episode.true_aim_error_and_radius_deg()
        errors.append(error)
        inside += error < radius
        if firing.decide(episode) == FIRE_ACTION:
            shot = episode.fire()
            return EngagementResult(
                "hit" if shot.hit else "miss",
                episode.steps,
                episode.elapsed_s,
                shot.miss_distance_m,
                errors[-1],
                tuple(errors),
                inside,
                episode.hold_steps,
                episode.limit_contacts,
            )
        episode.step(tracker.command(episode))
        if episode.done or episode.steps >= episode.config.max_steps:
            outcome = "lost" if episode.lost else "landed" if episode.landed else "horizon"
            return EngagementResult(
                outcome,
                episode.steps,
                None,
                None,
                None,
                tuple(errors),
                inside,
                episode.hold_steps,
                episode.limit_contacts,
            )


def _median(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if values else None


def summarize(results: Sequence[EngagementResult]) -> dict[str, Any]:
    count = len(results)
    outcomes = {name: 0 for name in ("hit", "miss", "lost", "landed", "horizon")}
    for result in results:
        outcomes[result.outcome] += 1
    shots = [result for result in results if result.fire_time_s is not None]
    errors = [error for result in results for error in result.true_errors_deg]
    return {
        "episodes": count,
        "hit_rate": outcomes["hit"] / count,
        "miss_rate": outcomes["miss"] / count,
        "no_shot_rate": (count - len(shots)) / count,
        "lost_rate": outcomes["lost"] / count,
        "outcomes": outcomes,
        "median_fire_time_s": _median([r.fire_time_s for r in shots]),
        "median_miss_distance_m": _median([r.miss_distance_m for r in shots]),
        "median_true_aim_error_at_fire_deg": _median([r.true_aim_error_at_fire_deg for r in shots]),
        "tracking_true_error_deg_median": _median(errors),
        "tracking_true_error_deg_p90": float(np.percentile(errors, 90)) if errors else None,
        "inside_radius_fraction": (
            sum(result.inside_radius_steps for result in results) / len(errors) if errors else None
        ),
        "hold_steps": sum(result.hold_steps for result in results),
        "limit_contacts": sum(result.limit_contacts for result in results),
    }


def evaluate(
    config: ExperimentConfig,
    trackers: dict[str, Callable[[], TrackerController]],
    firings: dict[str, Callable[[], FiringController]],
    combinations: Sequence[tuple[str, str]],
    *,
    episodes: int | None = None,
) -> dict[str, Any]:
    """Held-out launches (seeds from ``evaluation_seed``), identical for every row."""

    count = episodes or config.evaluation_episodes
    seeds = [config.evaluation_seed + index for index in range(count)]
    episode = SkeetEpisode(config.episode)
    report: dict[str, Any] = {"seeds": [seeds[0], seeds[-1]], "tracking": {}, "engagement": {}}
    for name, factory in trackers.items():
        tracker = factory()
        results = [run_engagement(episode, tracker, NeverFire(), seed) for seed in seeds]
        report["tracking"][name] = summarize(results)
    for tracker_name, firing_name in combinations:
        tracker = trackers[tracker_name]()
        firing = firings[firing_name]()
        results = [run_engagement(episode, tracker, firing, seed) for seed in seeds]
        report["engagement"][f"{tracker_name}+{firing_name}"] = summarize(results)
    return report


def tune_rule(config: ExperimentConfig, pid_lead_s: float) -> tuple[int, dict[str, float]]:
    """Choose the rule's consecutive-step count with the best hit rate on tuning
    tosses, using the tuned lead-compensated PID tracker."""

    episode = SkeetEpisode(config.episode)
    seeds = [config.tuning_seed + index for index in range(config.tuning_episodes)]
    scores: dict[str, float] = {}
    for consecutive in config.rule_consecutive_candidates:
        tracker, rule = PidTracker(pid_lead_s), RuleFiring(consecutive)
        results = [run_engagement(episode, tracker, rule, seed) for seed in seeds]
        scores[str(consecutive)] = summarize(results)["hit_rate"]
    best = max(config.rule_consecutive_candidates, key=lambda k: (scores[str(k)], -k))
    return best, scores


def tune_pid_lead(config: ExperimentConfig) -> tuple[float, dict[str, float]]:
    """Choose the PID lead with the lowest median true aim error on tuning launches
    (seeds from ``tuning_seed``, disjoint from the evaluation seeds)."""

    episode = SkeetEpisode(config.episode)
    seeds = [config.tuning_seed + index for index in range(config.tuning_episodes)]
    scores: dict[str, float] = {}
    for lead in config.pid_lead_candidates_s:
        tracker = PidTracker(lead)
        results = [run_engagement(episode, tracker, NeverFire(), seed) for seed in seeds]
        scores[f"{lead:.3f}"] = summarize(results)["tracking_true_error_deg_median"]
    best = min(config.pid_lead_candidates_s, key=lambda lead: scores[f"{lead:.3f}"])
    return best, scores


def format_report(report: dict[str, Any]) -> str:
    def number(value: float | None, digits: int = 3) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    lines = [
        "Tracking only (no pulses), true aim error to the object:",
        "  tracker   lost   median deg  p90 deg  inside radius  limit contacts",
    ]
    for name, row in report["tracking"].items():
        lines.append(
            f"  {name:<8}  {row['lost_rate']:.3f}  {number(row['tracking_true_error_deg_median']):>10}"
            f"  {number(row['tracking_true_error_deg_p90']):>7}"
            f"  {number(row['inside_radius_fraction']):>13}  {row['limit_contacts']:>14}"
        )
    lines += [
        "Engagements (at most one simulated light pulse per toss):",
        "  tracker+firing  hit    miss   no shot  median fire s  median miss m",
    ]
    for name, row in report["engagement"].items():
        lines.append(
            f"  {name:<14}  {row['hit_rate']:.3f}  {row['miss_rate']:.3f}  {row['no_shot_rate']:.3f}"
            f"    {number(row['median_fire_time_s']):>11}  {number(row['median_miss_distance_m']):>13}"
        )
    return "\n".join(lines)


# ----- training --------------------------------------------------------------------
def train_tracker(
    config: ExperimentConfig, log: Callable[[dict[str, float]], None] | None = None
) -> tuple[ActorCritic, list[dict[str, float]]]:
    env = SkeetTrackerEnv(config.episode, config.tracker_reward)
    return train_ppo(env, config.tracker_ppo, log=log)


def train_firing(
    config: ExperimentConfig,
    tracker: ActorCritic,
    log: Callable[[dict[str, float]], None] | None = None,
) -> tuple[ActorCritic, list[dict[str, float]]]:
    env = SkeetFiringEnv(
        PolicyTracker(policy_function(tracker)), config.episode, config.firing_reward
    )
    return train_ppo(env, config.firing_ppo, log=log)


def _git(*arguments: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )


def standard_evaluation(
    config: ExperimentConfig,
    tracker: ActorCritic,
    firing: ActorCritic,
    pid_lead_s: float,
    rule_consecutive: int,
    episodes: int | None = None,
) -> dict[str, Any]:
    report = evaluate(
        config,
        trackers={
            "pid": PidTracker,
            "pid_lead": lambda: PidTracker(pid_lead_s),
            "ppo": lambda: PolicyTracker(policy_function(tracker)),
        },
        firings={
            "rule": lambda: RuleFiring(rule_consecutive),
            "ppo": lambda: PolicyFiring(firing, config.firing_reward),
        },
        combinations=[
            ("pid", "rule"),
            ("pid_lead", "rule"),
            ("ppo", "rule"),
            ("ppo", "ppo"),
            ("pid_lead", "ppo"),
        ],
        episodes=episodes,
    )
    report["pid_lead_s"] = pid_lead_s
    report["rule_consecutive"] = rule_consecutive
    return report


def _progress(stage: str) -> Callable[[dict[str, float]], None]:
    def log(record: dict[str, float]) -> None:
        print(
            f"[{stage}] steps {int(record['steps']):>7}  episodes {int(record['episodes']):>4}  "
            f"mean return {record['mean_return']:9.2f}  mean length {record['mean_length']:6.1f}",
            flush=True,
        )

    return log


def command_train(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.tracker_steps:
        config = replace(
            config, tracker_ppo=replace(config.tracker_ppo, total_steps=args.tracker_steps)
        )
    if args.firing_steps:
        config = replace(
            config, firing_ppo=replace(config.firing_ppo, total_steps=args.firing_steps)
        )
    torch.set_num_threads(max(1, args.threads))
    stamp = datetime.now().astimezone().strftime("%Y-%m-%dT%H-%M-%S")
    output = args.output or Path("runs/skeet_ppo") / stamp
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, output / "config.toml")
    print("SIMULATION ONLY: light pulses are scored against simulated tosses; no hardware.")
    metadata: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "mode": "SIMULATION",
        "hardware_output": "none",
        "started_at": datetime.now().astimezone().isoformat(),
        "config": config.to_dict(),
        "config_path": str(args.config),
        "git": {"commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain"))},
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    _write_json(output / "run.json", metadata)

    pid_lead_s, lead_scores = tune_pid_lead(config)
    print(f"[pid] lead {pid_lead_s:.3f} s (median true error by lead: {lead_scores})")
    metadata["pid_lead_s"] = pid_lead_s
    metadata["pid_lead_scores_deg"] = lead_scores
    rule_consecutive, rule_scores = tune_rule(config, pid_lead_s)
    print(f"[rule] fire after {rule_consecutive} step(s) (tuning hit rate: {rule_scores})")
    metadata["rule_consecutive"] = rule_consecutive
    metadata["rule_hit_rates"] = rule_scores
    started = time.perf_counter()
    tracker, tracker_history = train_tracker(config, _progress("tracker"))
    save_policy(output / "tracker.pt", tracker, {"agent": "tracker"})
    tracker_seconds = time.perf_counter() - started
    started = time.perf_counter()
    firing, firing_history = train_firing(config, tracker, _progress("firing"))
    save_policy(output / "firing.pt", firing, {"agent": "firing"})
    firing_seconds = time.perf_counter() - started
    _write_json(
        output / "training_history.json", {"tracker": tracker_history, "firing": firing_history}
    )

    report = standard_evaluation(
        config, tracker, firing, pid_lead_s, rule_consecutive, args.episodes
    )
    _write_json(output / "evaluation.json", report)
    metadata.update(
        {
            "status": "completed",
            "ended_at": datetime.now().astimezone().isoformat(),
            "tracker_training_s": tracker_seconds,
            "firing_training_s": firing_seconds,
        }
    )
    _write_json(output / "run.json", metadata)
    print(format_report(report))
    print(f"saved: {output}")
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    config = load_config(args.config or args.run / "config.toml")
    tracker, _ = load_policy(args.run / "tracker.pt")
    firing, _ = load_policy(args.run / "firing.pt")
    report = standard_evaluation(
        config,
        tracker,
        firing,
        float(run["pid_lead_s"]),
        int(run["rule_consecutive"]),
        args.episodes,
    )
    print(format_report(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laser-turret-skeet-ppo",
        description="Train/evaluate the tracker + firing PPO agents in simulation.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train both agents, then evaluate")
    train.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    train.add_argument("--output", type=Path, help="default: runs/skeet_ppo/<timestamp>")
    train.add_argument("--tracker-steps", type=int, help="override tracker total steps")
    train.add_argument("--firing-steps", type=int, help="override firing total steps")
    train.add_argument("--episodes", type=int, help="override evaluation episodes")
    train.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    evaluate_parser = commands.add_parser("evaluate", help="re-evaluate a saved run")
    evaluate_parser.add_argument("--run", type=Path, required=True)
    evaluate_parser.add_argument("--config", type=Path, help="default: the run's config.toml copy")
    evaluate_parser.add_argument("--episodes", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        return command_train(args)
    return command_evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
