"""Small supervised imitation policy for the validated handheld firing baseline.

Training and inference have no camera, serial, motor or laser dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURES = (
    "alignment_ratio",
    "wobble_ratio",
    "aligned_dwell_s",
    "history_coverage_s",
    "sample_count",
    "detection_confidence",
    "angular_speed_deg_s",
    "uncertainty_ratio",
)
SCHEMA = "laser_turret.handheld_wait_fire/v1"


def feature_vector(samples, goal, error_rad, settled_s, tolerance_rad, confidence, uncertainty_m):
    """Same measured features in generated training episodes and live inference."""
    values = (*goal, error_rad, settled_s, tolerance_rad, confidence, uncertainty_m)
    if (
        not all(math.isfinite(v) for v in values)
        or tolerance_rad <= 0
        or error_rad < 0
        or settled_s < 0
        or not 0 <= confidence <= 1
        or uncertainty_m < 0
    ):
        return None
    rows = np.asarray(list(samples), dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 3 or not np.isfinite(rows).all():
        return None
    coverage = float(rows[-1, 0] - rows[0, 0])
    if coverage < 0 or (len(rows) > 1 and np.any(np.diff(rows[:, 0]) <= 0)):
        return None
    spread = float(np.ptp(rows[:, 1:], axis=0).max())
    speed = (
        0
        if coverage == 0
        else math.degrees(float(np.linalg.norm(rows[-1, 1:] - rows[0, 1:]))) / coverage
    )
    return np.array(
        [
            error_rad / tolerance_rad,
            spread / tolerance_rad,
            settled_s,
            coverage,
            len(rows),
            confidence,
            speed,
            uncertainty_m / 0.0375,
        ],
        dtype=float,
    )


@dataclass(frozen=True)
class WaitFireDecision:
    action: str
    leaf_fire_fraction: float


class WaitFireModel:
    def __init__(self, artifact, *, require_accepted=True):
        if artifact.get("schema") != SCHEMA or artifact.get("features") != list(FEATURES):
            raise ValueError("incompatible WAIT/FIRE model schema or feature order")
        self.threshold = artifact["fire_threshold"]
        if not isinstance(self.threshold, (float, int)) or not 0 < self.threshold <= 1:
            raise ValueError("invalid firing threshold")
        if require_accepted and not artifact.get("acceptance", {}).get("passed", False):
            raise ValueError("WAIT/FIRE model has not passed held-out acceptance")
        self.tree = artifact["tree"]
        self.artifact = artifact
        self._validate(self.tree)

    def _validate(self, node, depth=0):
        if depth > 12 or not isinstance(node, dict):
            raise ValueError("invalid decision tree")
        probability = node.get("fire_fraction")
        if (
            not isinstance(probability, (float, int))
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError("invalid leaf probability")
        if "feature" in node:
            index = node["feature"]
            if not isinstance(index, int) or not 0 <= index < len(FEATURES):
                raise ValueError("invalid decision feature")
            if not math.isfinite(node["threshold"]):
                raise ValueError("invalid decision threshold")
            self._validate(node["left"], depth + 1)
            self._validate(node["right"], depth + 1)

    @classmethod
    def load(cls, path, *, require_accepted=True):
        path = Path(path)
        model = cls(json.loads(path.read_text()), require_accepted=require_accepted)
        model.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        return model

    def decide(self, features):
        if features is None:
            return WaitFireDecision("WAIT", 0.0)
        x = np.asarray(features, dtype=float)
        if x.shape != (len(FEATURES),) or not np.isfinite(x).all() or np.any(x < 0) or x[5] > 1:
            return WaitFireDecision("WAIT", 0.0)
        node = self.tree
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        probability = float(node["fire_fraction"])
        return WaitFireDecision("FIRE" if probability >= self.threshold else "WAIT", probability)

    def predict(self, x):
        return np.array([self.decide(row).action == "FIRE" for row in x], dtype=bool)


def fit_tree(x, y, *, max_depth=8, min_leaf=12):
    """CART-style binary tree; learn splits by minimizing training Gini impurity."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or y.shape != (len(x),) or not len(x):
        raise ValueError("invalid training arrays")
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all() or max_depth > 12:
        raise ValueError("invalid training values")

    def grow(indices, depth):
        labels = y[indices]
        total = len(indices)
        positive = labels.sum()
        node = {"samples": total, "fire_fraction": float(positive / total)}
        if depth >= max_depth or total < 2 * min_leaf or positive in (0, total):
            return node
        best = None
        parent = 2 * positive * (total - positive) / total
        for feature in range(x.shape[1]):
            order = indices[np.argsort(x[indices, feature], kind="stable")]
            values = x[order, feature]
            left_n = np.arange(1, total, dtype=float)
            right_n = total - left_n
            left_p = np.cumsum(y[order])[:-1]
            right_p = positive - left_p
            costs = (
                2 * left_p * (left_n - left_p) / left_n
                + 2 * right_p * (right_n - right_p) / right_n
            )
            valid = (left_n >= min_leaf) & (right_n >= min_leaf) & (values[:-1] < values[1:])
            costs[~valid] = np.inf
            split = int(costs.argmin())
            cost = float(costs[split])
            if cost < parent - 1e-9 and (best is None or cost < best[0]):
                best = (
                    cost,
                    feature,
                    float((values[split] + values[split + 1]) / 2),
                    order,
                    split + 1,
                )
        if best is None:
            return node
        _, feature, threshold, order, split = best
        node.update(
            feature=feature,
            threshold=threshold,
            left=grow(order[:split], depth + 1),
            right=grow(order[split:], depth + 1),
        )
        return node

    return grow(np.arange(len(x)), 0)
