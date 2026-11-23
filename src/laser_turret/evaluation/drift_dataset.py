from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from math import exp, log
from pathlib import Path
from typing import Any

FEATURE_NAMES = (
    "template_score",
    "histogram_score",
    "aspect_score",
    "combined_score",
    "anchor_template_score",
    "anchor_histogram_score",
    "anchor_aspect_score",
    "anchor_combined_score",
    "score_delta",
    "score_rolling_mean",
    "visible_fraction",
    "bbox_area_fraction",
)
LABEL_TO_INT = {"good": 0, "drift": 1, "uncertain": -1}


@dataclass(frozen=True, slots=True)
class DriftExample:
    session_id: str
    frame_id: int
    timestamp_s: float
    split: str
    label: int
    features: tuple[float, ...]

    def to_row(self) -> dict[str, object]:
        row: dict[str, object] = {
            "session_id": self.session_id,
            "frame_id": self.frame_id,
            "timestamp_s": self.timestamp_s,
            "split": self.split,
            "label": self.label,
        }
        row.update(dict(zip(FEATURE_NAMES, self.features, strict=True)))
        return row


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    samples: int
    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True, slots=True)
class LogisticDriftModel:
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    threshold: float

    def predict_probability(self, features: Sequence[float]) -> float:
        from math import exp

        if len(features) != len(self.feature_names):
            raise ValueError("feature count does not match model")
        standardized = [
            (float(value) - mean) / scale
            for value, mean, scale in zip(features, self.means, self.scales, strict=True)
        ]
        logit = self.bias + sum(
            weight * value for weight, value in zip(self.weights, standardized, strict=True)
        )
        if logit >= 0.0:
            return 1.0 / (1.0 + exp(-logit))
        exponential = exp(logit)
        return exponential / (1.0 + exponential)

    def predict(self, features: Sequence[float]) -> int:
        return int(self.predict_probability(features) > self.threshold)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if "event" not in record:
                raise ValueError(f"missing event field on line {line_number}: {path}")
            events.append(record)
    return events


def load_drift_labels(path: Path) -> dict[int, str]:
    labels: dict[int, str] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("event") != "drift_label":
                raise ValueError(f"unexpected event on drift-label line {line_number}")
            label = str(record.get("label"))
            if label not in LABEL_TO_INT:
                raise ValueError(f"invalid drift label on line {line_number}: {label}")
            frame_id = int(record["frame_id"])
            if frame_id in labels:
                raise ValueError(f"duplicate drift label for frame {frame_id}")
            labels[frame_id] = label
    return labels


def select_drift_annotation_frames(
    events: Sequence[dict[str, Any]],
    *,
    every: int = 6,
    context_observations: int = 15,
    maximum: int = 180,
) -> list[int]:
    if every < 1 or context_observations < 0:
        raise ValueError("sampling intervals must be nonnegative and --every must be positive")
    observations = [
        int(event["frame_id"]) for event in events if event.get("event") == "appearance_observation"
    ]
    if not observations:
        return []
    selected = set(observations[::every])
    failure_frames = [
        int(event["frame_id"]) for event in events if event.get("event") == "tracker_invalid"
    ]
    previous_target_state: str | None = None
    for event in events:
        if event.get("event") != "target_sample":
            continue
        state = str(event.get("state"))
        if state == "lost" and previous_target_state != "lost":
            failure_frames.append(int(event["frame_id"]))
        previous_target_state = state
    failure_frames = sorted(set(failure_frames))
    for failure_frame in failure_frames:
        preceding = [frame for frame in observations if frame < failure_frame]
        selected.update(preceding[-context_observations:])
    ordered = sorted(selected)
    if maximum > 0 and len(ordered) > maximum:
        priority = {
            frame
            for failure_frame in failure_frames
            for frame in [value for value in observations if value < failure_frame][
                -context_observations:
            ]
        }
        priority_ordered = sorted(priority)
        remaining_slots = max(0, maximum - len(priority_ordered))
        regular = [frame for frame in ordered if frame not in priority]
        if remaining_slots and regular:
            indexes = [
                round(index * (len(regular) - 1) / max(1, remaining_slots - 1))
                for index in range(remaining_slots)
            ]
            priority_ordered.extend(regular[index] for index in indexes)
        ordered = sorted(set(priority_ordered))[:maximum]
    return ordered


def assign_session_splits(
    session_ids: Iterable[str],
    seed: int = 530,
    *,
    session_labels: dict[str, set[int]] | None = None,
) -> dict[str, str]:
    unique = sorted(set(session_ids))
    if not unique:
        return {}
    randomized = unique.copy()
    random.Random(seed).shuffle(randomized)
    if len(randomized) == 1:
        return {randomized[0]: "train"}
    if len(randomized) == 2:
        return {randomized[0]: "train", randomized[1]: "test"}
    validation_session, test_session = randomized[-2:]
    if session_labels is not None:
        mixed_sessions = [
            session_id
            for session_id in randomized
            if {0, 1}.issubset(session_labels.get(session_id, set()))
        ]
        if len(mixed_sessions) >= 3:
            validation_session, test_session = mixed_sessions[-2:]
        elif len(mixed_sessions) == 2:
            # Keep one mixed session in training so the classifier can still learn
            # both classes; use the other for threshold calibration.
            validation_session = mixed_sessions[-1]
            test_session = next(
                session_id
                for session_id in reversed(randomized)
                if session_id not in mixed_sessions
            )
    assignments = {session_id: "train" for session_id in randomized}
    assignments[validation_session] = "validation"
    assignments[test_session] = "test"
    return assignments


def _visible_fraction(bbox: dict[str, Any], frame_width: float, frame_height: float) -> float:
    x, y = float(bbox["x"]), float(bbox["y"])
    width, height = float(bbox["width"]), float(bbox["height"])
    if width <= 0.0 or height <= 0.0:
        return 0.0
    visible_width = max(0.0, min(x + width, frame_width) - max(x, 0.0))
    visible_height = max(0.0, min(y + height, frame_height) - max(y, 0.0))
    return visible_width * visible_height / (width * height)


def _crop_bbox(frame: Any, bbox: dict[str, Any]) -> Any | None:
    frame_height, frame_width = frame.shape[:2]
    x = max(0, min(round(float(bbox["x"])), frame_width - 1))
    y = max(0, min(round(float(bbox["y"])), frame_height - 1))
    right = max(0, min(round(float(bbox["x"]) + float(bbox["width"])), frame_width))
    bottom = max(0, min(round(float(bbox["y"]) + float(bbox["height"])), frame_height))
    if right - x < 12 or bottom - y < 12:
        return None
    return frame[y:bottom, x:right]


def _anchor_match(cv2: Any, anchor: Any, region: Any) -> tuple[float, float, float, float]:
    anchor_gray = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)
    region_gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    resized_anchor = cv2.resize(
        anchor_gray,
        (region_gray.shape[1], region_gray.shape[0]),
        interpolation=(
            cv2.INTER_AREA if anchor_gray.shape[0] > region_gray.shape[0] else cv2.INTER_LINEAR
        ),
    )
    raw_template = float(cv2.matchTemplate(region_gray, resized_anchor, cv2.TM_CCOEFF_NORMED)[0, 0])
    template_score = max(0.0, min(1.0, raw_template))

    def histogram(image: Any) -> Any:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        value = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        return cv2.normalize(value, value, alpha=1.0, norm_type=cv2.NORM_L1)

    correlation = cv2.compareHist(histogram(anchor), histogram(region), cv2.HISTCMP_CORREL)
    histogram_score = max(0.0, min(1.0, (correlation + 1.0) / 2.0))
    anchor_aspect = anchor.shape[1] / anchor.shape[0]
    region_aspect = region.shape[1] / region.shape[0]
    aspect_score = exp(-abs(log(max(region_aspect, 1e-6) / anchor_aspect)))
    combined = 0.5 * template_score + 0.3 * histogram_score + 0.2 * aspect_score
    return template_score, histogram_score, aspect_score, combined


def extract_anchor_features(
    session: Path,
    events: Sequence[dict[str, Any]],
    frame_ids: Iterable[int],
) -> dict[int, tuple[float, float, float, float]]:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required to extract immutable-anchor features") from error
    selected = next(
        (
            event
            for event in events
            if event.get("event") == "target_selected" and event.get("bbox") is not None
        ),
        None,
    )
    if selected is None:
        raise ValueError(f"session has no target_selected anchor: {session}")
    samples = {
        int(event["frame_id"]): event
        for event in events
        if event.get("event") == "target_sample" and event.get("bbox") is not None
    }
    capture = cv2.VideoCapture(str(session / "capture.mp4"))
    if not capture.isOpened():
        raise RuntimeError(f"could not open session video: {session / 'capture.mp4'}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(selected["frame_id"]))
        ok, anchor_frame = capture.read()
        if not ok:
            raise RuntimeError(f"could not read anchor frame {selected['frame_id']}")
        anchor = _crop_bbox(anchor_frame, selected["bbox"])
        if anchor is None:
            raise ValueError("selected anchor box is too small or outside the frame")
        results: dict[int, tuple[float, float, float, float]] = {}
        for frame_id in sorted(set(frame_ids)):
            sample = samples.get(frame_id)
            if sample is None:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"could not read video frame {frame_id}")
            region = _crop_bbox(frame, sample["bbox"])
            if region is not None:
                results[frame_id] = _anchor_match(cv2, anchor, region)
        return results
    finally:
        capture.release()


def build_session_examples(
    session: Path,
    *,
    split: str,
    labels_path: Path | None = None,
    anchor_feature_provider: Callable[
        [Path, Sequence[dict[str, Any]], Iterable[int]],
        dict[int, tuple[float, float, float, float]],
    ] = extract_anchor_features,
) -> list[DriftExample]:
    metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
    frame_width, frame_height = (float(value) for value in metadata["frame_size"])
    events = load_events(session / "tracks.jsonl")
    labels = load_drift_labels(labels_path or session / "drift_labels.jsonl")
    samples = {
        int(event["frame_id"]): event
        for event in events
        if event.get("event") == "target_sample" and event.get("bbox") is not None
    }
    observations = sorted(
        (event for event in events if event.get("event") == "appearance_observation"),
        key=lambda event: int(event["frame_id"]),
    )
    anchor_features = anchor_feature_provider(session, events, labels)
    recent_scores: deque[float] = deque(maxlen=5)
    previous_score: float | None = None
    examples: list[DriftExample] = []
    for observation in observations:
        frame_id = int(observation["frame_id"])
        score = float(observation["score"])
        rolling_mean = sum(recent_scores) / len(recent_scores) if recent_scores else score
        score_delta = 0.0 if previous_score is None else score - previous_score
        recent_scores.append(score)
        previous_score = score
        if frame_id not in labels:
            continue
        sample = samples.get(frame_id)
        anchor = anchor_features.get(frame_id)
        if sample is None or anchor is None:
            continue
        bbox = sample["bbox"]
        features = (
            float(observation["template_score"]),
            float(observation["histogram_score"]),
            float(observation["aspect_score"]),
            score,
            *anchor,
            score_delta,
            rolling_mean,
            _visible_fraction(bbox, frame_width, frame_height),
            float(bbox["width"]) * float(bbox["height"]) / (frame_width * frame_height),
        )
        examples.append(
            DriftExample(
                session_id=session.name,
                frame_id=frame_id,
                timestamp_s=float(observation["timestamp_s"]),
                split=split,
                label=LABEL_TO_INT[labels[frame_id]],
                features=features,
            )
        )
    return examples


def write_dataset(path: Path, examples: Sequence[DriftExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["session_id", "frame_id", "timestamp_s", "split", "label", *FEATURE_NAMES]
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(example.to_row() for example in examples)


def read_dataset(path: Path) -> list[DriftExample]:
    examples: list[DriftExample] = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            examples.append(
                DriftExample(
                    session_id=row["session_id"],
                    frame_id=int(row["frame_id"]),
                    timestamp_s=float(row["timestamp_s"]),
                    split=row["split"],
                    label=int(row["label"]),
                    features=tuple(float(row[name]) for name in FEATURE_NAMES),
                )
            )
    return examples


def dataset_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_metrics(labels: Sequence[int], predictions: Sequence[int]) -> BinaryMetrics:
    if len(labels) != len(predictions):
        raise ValueError("labels and predictions must have equal length")
    true_positive = sum(
        label == 1 and prediction == 1 for label, prediction in zip(labels, predictions)
    )
    true_negative = sum(
        label == 0 and prediction == 0 for label, prediction in zip(labels, predictions)
    )
    false_positive = sum(
        label == 0 and prediction == 1 for label, prediction in zip(labels, predictions)
    )
    false_negative = sum(
        label == 1 and prediction == 0 for label, prediction in zip(labels, predictions)
    )
    count = len(labels)
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else None
    recall = true_positive / recall_denominator if recall_denominator else None
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0.0
        else None
    )
    return BinaryMetrics(
        samples=count,
        true_positive=true_positive,
        true_negative=true_negative,
        false_positive=false_positive,
        false_negative=false_negative,
        accuracy=(true_positive + true_negative) / count if count else None,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def train_logistic_regression(
    examples: Sequence[DriftExample],
    *,
    learning_rate: float = 0.05,
    epochs: int = 2000,
    l2: float = 0.01,
) -> LogisticDriftModel:
    try:
        import numpy as np
    except ImportError as error:
        raise RuntimeError("NumPy is required to train the drift model") from error
    training = [example for example in examples if example.split == "train" and example.label >= 0]
    if not training:
        raise ValueError("dataset contains no labeled training examples")
    labels = np.asarray([example.label for example in training], dtype=float)
    if len(set(labels.tolist())) < 2:
        raise ValueError("training split must contain both good and drift labels")
    features = np.asarray([example.features for example in training], dtype=float)
    means = features.mean(axis=0)
    scales = features.std(axis=0)
    scales[scales < 1e-9] = 1.0
    standardized = (features - means) / scales
    weights = np.zeros(standardized.shape[1], dtype=float)
    bias = 0.0
    positive_weight = len(labels) / (2.0 * labels.sum())
    negative_weight = len(labels) / (2.0 * (len(labels) - labels.sum()))
    sample_weights = np.where(labels == 1.0, positive_weight, negative_weight)
    for _ in range(epochs):
        logits = np.clip(standardized @ weights + bias, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        errors = (probabilities - labels) * sample_weights
        weights -= learning_rate * ((standardized.T @ errors) / len(labels) + l2 * weights)
        bias -= learning_rate * float(errors.mean())
    model = LogisticDriftModel(
        feature_names=FEATURE_NAMES,
        means=tuple(float(value) for value in means),
        scales=tuple(float(value) for value in scales),
        weights=tuple(float(value) for value in weights),
        bias=float(bias),
        threshold=0.5,
    )
    validation = [
        example for example in examples if example.split == "validation" and example.label >= 0
    ]
    validation_labels = {example.label for example in validation}
    if validation and validation_labels == {0, 1}:
        thresholds = [value / 100.0 for value in range(5, 96, 5)]
        best_threshold = max(
            thresholds,
            key=lambda threshold: (
                binary_metrics(
                    [example.label for example in validation],
                    [
                        int(model.predict_probability(example.features) >= threshold)
                        for example in validation
                    ],
                ).f1
                or 0.0
            ),
        )
        model = LogisticDriftModel(
            feature_names=model.feature_names,
            means=model.means,
            scales=model.scales,
            weights=model.weights,
            bias=model.bias,
            threshold=best_threshold,
        )
    elif validation and validation_labels == {0}:
        highest_clean_probability = max(
            model.predict_probability(example.features) for example in validation
        )
        model = LogisticDriftModel(
            feature_names=model.feature_names,
            means=model.means,
            scales=model.scales,
            weights=model.weights,
            bias=model.bias,
            threshold=min(1.0, max(0.5, highest_clean_probability + 1e-6)),
        )
    return model


def evaluate_model(
    model: LogisticDriftModel, examples: Sequence[DriftExample], split: str
) -> BinaryMetrics:
    selected = [example for example in examples if example.split == split and example.label >= 0]
    return binary_metrics(
        [example.label for example in selected],
        [model.predict(example.features) for example in selected],
    )
