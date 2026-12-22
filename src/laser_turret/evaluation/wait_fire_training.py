"""Synthetic handheld trajectories for supervised imitation and held-out comparison.

This is a provisional angular plant, not a measured digital twin or camera test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

from ..turret.learned_wait_fire import FEATURES, SCHEMA, WaitFireModel, feature_vector, fit_tree

CASES = (
    "steady",
    "hand_tremor",
    "relocate_and_hold",
    "continuous_sweep",
    "near_limits",
    "occlusion_and_noise",
)


def generate_episode(seed, case):
    rng = np.random.default_rng(seed)
    fps = float(rng.uniform(20, 35))
    times = np.arange(0, 10, 1 / fps)
    distance = float(rng.uniform(0.35, 1.3))
    radius = math.asin(min(1, 0.0375 / distance))
    tolerance = min(math.radians(1.5), 0.5 * radius - math.radians(0.25))
    start = np.radians(rng.uniform([-25, -15], [25, 15]))
    end = start + np.radians(rng.uniform([-18, -10], [18, 10]))
    if case == "near_limits":
        start = np.radians([rng.choice([-1, 1]) * rng.uniform(37, 44), rng.uniform(-24, 24)])
        end = -start
    amplitude = math.radians(float(rng.uniform(0.02, 0.12)))
    if case == "hand_tremor":
        amplitude = math.radians(float(rng.uniform(0.12, 0.65)))
    frequency = rng.uniform(3, 9, size=2)
    phase = rng.uniform(0, 2 * math.pi, size=2)
    delay = int(rng.integers(0, 3))
    lag = float(rng.uniform(0.03, 0.11))
    max_rate = math.radians(float(rng.uniform(30, 50)))
    max_accel = float(rng.uniform(3, 7))
    history = deque(maxlen=40)
    measured = []
    rows, labels, usable_flags, goals, joints, allowances = [], [], [], [], [], []
    position = start + np.radians(rng.uniform(-5, 5, size=2))
    velocity = np.zeros(2)
    aligned_since = None
    for i, now in enumerate(times):
        fraction = float(np.clip((now - 4.2) / 1.1, 0, 1))
        fraction = fraction * fraction * (3 - 2 * fraction)
        truth = start + (end - start) * fraction
        if case == "continuous_sweep":
            truth = start + np.radians([12 * math.sin(now * 1.8), 7 * math.cos(now * 1.3)])
        truth = truth + amplitude * np.sin(2 * math.pi * frequency * now + phase)
        noise = math.radians(float(rng.uniform(0.015, 0.07)))
        if case == "occlusion_and_noise":
            noise *= 2.5
        observation = truth + rng.normal(0, noise, size=2)
        measured.append(observation)
        goal = measured[max(0, i - delay)]
        limits = np.radians([40, 25])
        command = np.clip(goal, -limits, limits)
        desired_velocity = np.clip((command - position) / lag, -max_rate, max_rate)
        dt = 1 / fps
        velocity += np.clip(desired_velocity - velocity, -max_accel * dt, max_accel * dt)
        position = np.clip(position + velocity * dt, -limits, limits)
        confidence = float(np.clip(rng.normal(0.72, 0.10), 0.05, 0.99))
        missing = case == "occlusion_and_noise" and (
            2.0 < now < 2.3 or 6.1 < now < 6.45 or rng.random() < 0.035
        )
        usable = not missing and confidence >= 0.25 and bool(np.all(abs(goal) <= limits))
        error = float(abs(goal - position).max())
        if usable:
            history.append((float(now), float(goal[0]), float(goal[1])))
            while history and now - history[0][0] > 0.35:
                history.popleft()
            if error <= tolerance:
                aligned_since = now if aligned_since is None else aligned_since
            else:
                aligned_since = None
            dwell = 0 if aligned_since is None else float(now - aligned_since)
            features = feature_vector(
                history, goal, error, dwell, tolerance, confidence, distance * noise
            )
        else:
            history.clear()
            aligned_since = None
            features = np.array([2, 2, 0, 0, 0, 0, 0, 1], dtype=float)
        # Explicit imitation teacher: reproduce the saved best controller's
        # stable-enough start criterion. Labels are not human ground truth.
        ready = bool(
            usable
            and features[0] <= 1
            and features[1] <= 1
            and features[2] >= 0.35
            and features[3] >= 0.28
            and features[4] >= 6
        )
        rows.append(features)
        labels.append(ready)
        usable_flags.append(usable)
        goals.append(goal.copy())
        joints.append(position.copy())
        allowances.append(tolerance)
    return {
        "seed": seed,
        "case": case,
        "x": np.asarray(rows),
        "y": np.asarray(labels, dtype=bool),
        "time": times,
        "usable": np.asarray(usable_flags),
        "goal": np.asarray(goals),
        "joints": np.asarray(joints),
        "tolerance": np.asarray(allowances),
        "position_id": (times >= 4.2).astype(int),
    }


def dataset(seed, episodes):
    return [generate_episode(seed + i, CASES[i % len(CASES)]) for i in range(episodes)]


def classification(y, prediction):
    tp = int(np.sum(y & prediction))
    fp = int(np.sum(~y & prediction))
    fn = int(np.sum(y & ~prediction))
    tn = int(np.sum(~y & ~prediction))
    return {
        "samples": len(y),
        "true_fire": tp,
        "false_fire": fp,
        "missed_fire": fn,
        "true_wait": tn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "false_fire_rate": fp / max(fp + tn, 1),
        "agreement": (tp + tn) / len(y),
    }


def cycle_estimates(episode, requests):
    """Compare starts and two-second completions on an identical provisional trace."""
    events = []
    waiting = False
    previous = None
    i = 0
    while i < len(requests):
        goal = episode["goal"][i]
        if waiting and abs(goal - previous).max() >= math.radians(3):
            waiting = False
        if not waiting and requests[i]:
            start = i
            stop = i + 1
            aim = episode["joints"][i]
            while stop < len(requests) and episode["time"][stop] - episode["time"][start] < 2:
                if (
                    not episode["usable"][stop]
                    or abs(episode["goal"][stop] - aim).max() > episode["tolerance"][stop]
                ):
                    break
                stop += 1
            complete = stop < len(requests) and episode["time"][stop] - episode["time"][start] >= 2
            events.append(
                {
                    "time_s": float(episode["time"][start]),
                    "position_id": int(episode["position_id"][start]),
                    "complete_two_seconds": bool(complete),
                }
            )
            previous = goal.copy()
            waiting = True
            i = stop
        else:
            i += 1
    return events


def evaluate(model, episodes):
    ys = []
    predictions = []
    delays = []
    baseline_events = 0
    learned_events = 0
    baseline_complete = 0
    learned_complete = 0
    missed_positions = 0
    per_case = {}
    for episode in episodes:
        prediction = model.predict(episode["x"])
        ys.append(episode["y"])
        predictions.append(prediction)
        baseline = cycle_estimates(episode, episode["y"])
        # The live model may request FIRE, but independent baseline gates still veto it.
        learned = cycle_estimates(episode, episode["y"] & prediction)
        baseline_events += len(baseline)
        learned_events += len(learned)
        baseline_complete += sum(e["complete_two_seconds"] for e in baseline)
        learned_complete += sum(e["complete_two_seconds"] for e in learned)
        for event in baseline:
            match = next(
                (
                    e
                    for e in learned
                    if e["position_id"] == event["position_id"]
                    and e["time_s"] >= event["time_s"] - 0.001
                ),
                None,
            )
            if match is None:
                missed_positions += 1
            else:
                delays.append(max(0, match["time_s"] - event["time_s"]))
        per_case.setdefault(episode["case"], []).append((episode["y"], prediction))
    result = classification(np.concatenate(ys), np.concatenate(predictions))
    result.update(
        episodes=len(episodes),
        baseline_illumination_attempts=baseline_events,
        learned_illumination_attempts=learned_events,
        baseline_estimated_two_second_completions=baseline_complete,
        learned_estimated_two_second_completions=learned_complete,
        missed_baseline_positions=missed_positions,
        extra_start_delay_s_median=float(np.median(delays)) if delays else None,
        extra_start_delay_s_p95=float(np.percentile(delays, 95)) if delays else None,
        per_case={
            case: classification(
                np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
            )
            for case, rows in per_case.items()
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("config/models/handheld_wait_fire.json")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("docs/verification/handheld_wait_fire_evaluation.json")
    )
    args = parser.parse_args()
    training = dataset(530, 240)
    validation = dataset(10530, 80)
    x = np.concatenate([e["x"] for e in training])
    y = np.concatenate([e["y"] for e in training])
    tree = fit_tree(x, y, max_depth=8, min_leaf=12)
    artifact = {
        "schema": SCHEMA,
        "features": list(FEATURES),
        "tree": tree,
        "fire_threshold": 0.9,
        "algorithm": "shallow CART binary classifier; supervised imitation, not reinforcement learning",
        "teacher": "saved static-demo stability/alignment start rule",
        "training": {
            "seed_start": 530,
            "episodes": 240,
            "frames": len(x),
            "max_depth": 8,
            "min_leaf": 12,
        },
        "acceptance": {"passed": False},
        "scope": "synthetic handheld angular trajectories; hardware transfer unverified",
    }
    choices = []
    for threshold in (0.5, 0.8, 0.9, 0.95, 1.0):
        artifact["fire_threshold"] = threshold
        model = WaitFireModel(artifact, require_accepted=False)
        metrics = evaluate(model, validation)
        choices.append((threshold, metrics))
    eligible = [
        row
        for row in choices
        if row[1]["precision"] >= 0.995 and row[1]["false_fire_rate"] <= 0.001
    ]
    selected = max(eligible or choices, key=lambda row: (row[1]["recall"], row[0]))
    artifact["fire_threshold"] = selected[0]
    model = WaitFireModel(artifact, require_accepted=False)
    # Test seeds are never used for fitting, pruning or threshold selection.
    testing = dataset(30530, 300)
    test = evaluate(model, testing)
    passed = (
        test["precision"] >= 0.995
        and test["recall"] >= 0.98
        and test["false_fire_rate"] <= 0.001
        and test["missed_baseline_positions"] == 0
        and test["extra_start_delay_s_p95"] is not None
        and test["extra_start_delay_s_p95"] <= 0.15
        and test["learned_estimated_two_second_completions"]
        >= 0.95 * test["baseline_estimated_two_second_completions"]
    )
    artifact["acceptance"] = {
        "passed": bool(passed),
        "test_episodes": 300,
        "test_seed_start": 30530,
        "precision": test["precision"],
        "recall": test["recall"],
        "false_fire_rate": test["false_fire_rate"],
        "report": str(args.report),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    report = {
        "mode": "SIMULATION_ONLY",
        "hardware_opened": False,
        "method": "supervised imitation of existing baseline decisions; not independent human labels",
        "simulation": "provisional bounded angular plant; not measured hardware dynamics or YOLO replay",
        "training": {"episodes": 240, "seed_range": [530, 769], "frames": len(x)},
        "validation": {
            "episodes": 80,
            "seed_range": [10530, 10609],
            "selected_threshold": selected[0],
            "candidates": [{"threshold": t, "metrics": m} for t, m in choices],
        },
        "held_out_test_seed_range": [30530, 30829],
        "test": test,
        "passed": bool(passed),
        "model_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": bool(passed), "model": str(args.output), "test": test}, indent=2))
    if not passed:
        raise SystemExit("Held-out acceptance failed; model remains disabled")


if __name__ == "__main__":
    main()
