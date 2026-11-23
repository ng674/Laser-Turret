import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

from laser_turret.evaluation.drift_dataset import (
    FEATURE_NAMES,
    DriftExample,
    assign_session_splits,
    binary_metrics,
    build_session_examples,
    evaluate_model,
    read_dataset,
    select_drift_annotation_frames,
    train_logistic_regression,
    write_dataset,
)


class DriftDatasetTests(unittest.TestCase):
    def test_temporal_features_use_unlabeled_intermediate_observations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session-a"
            session.mkdir()
            (session / "session.json").write_text(
                json.dumps({"frame_size": [100, 100]}), encoding="utf-8"
            )
            events = []
            for frame_id, score in ((5, 0.9), (10, 0.7), (15, 0.6)):
                events.extend(
                    [
                        {
                            "event": "appearance_observation",
                            "frame_id": frame_id,
                            "timestamp_s": frame_id / 30,
                            "score": score,
                            "template_score": score,
                            "histogram_score": score,
                            "aspect_score": 1.0,
                        },
                        {
                            "event": "target_sample",
                            "frame_id": frame_id,
                            "bbox": {"x": 10, "y": 10, "width": 20, "height": 30},
                        },
                    ]
                )
            (session / "tracks.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
            )
            labels = session / "drift_labels.jsonl"
            labels.write_text(
                json.dumps({"event": "drift_label", "frame_id": 15, "label": "drift"}) + "\n",
                encoding="utf-8",
            )
            examples = build_session_examples(
                session,
                split="train",
                anchor_feature_provider=lambda _session, _events, frame_ids: {
                    frame_id: (0.5, 0.6, 0.7, 0.6) for frame_id in frame_ids
                },
            )
        self.assertEqual(len(examples), 1)
        score_delta_index = FEATURE_NAMES.index("score_delta")
        rolling_index = FEATURE_NAMES.index("score_rolling_mean")
        self.assertAlmostEqual(examples[0].features[score_delta_index], -0.1)
        self.assertAlmostEqual(examples[0].features[rolling_index], 0.8)

    def test_sampling_includes_context_before_invalid_track(self) -> None:
        events = [
            {"event": "appearance_observation", "frame_id": frame} for frame in range(10, 110, 10)
        ]
        events.append({"event": "tracker_invalid", "frame_id": 101})
        selected = select_drift_annotation_frames(
            events, every=4, context_observations=3, maximum=20
        )
        self.assertTrue({80, 90, 100}.issubset(selected))
        self.assertIn(10, selected)

    def test_sampling_includes_context_before_tracker_reported_loss(self) -> None:
        events = [
            {"event": "appearance_observation", "frame_id": frame} for frame in range(10, 110, 10)
        ]
        events.extend(
            [
                {"event": "target_sample", "frame_id": 99, "state": "tracking"},
                {"event": "target_sample", "frame_id": 101, "state": "lost"},
            ]
        )
        selected = select_drift_annotation_frames(
            events, every=10, context_observations=2, maximum=20
        )
        self.assertTrue({90, 100}.issubset(selected))

    def test_session_splits_never_divide_a_session(self) -> None:
        assignments = assign_session_splits(["a", "b", "c", "a"], seed=530)
        self.assertEqual(set(assignments), {"a", "b", "c"})
        self.assertEqual(set(assignments.values()), {"train", "validation", "test"})

    def test_session_splits_put_mixed_sessions_in_every_split_when_possible(self) -> None:
        labels = {
            "clean-a": {0},
            "clean-b": {0},
            "mixed-a": {0, 1},
            "mixed-b": {0, 1},
            "mixed-c": {0, 1},
        }
        assignments = assign_session_splits(labels, seed=530, session_labels=labels)
        mixed_splits = {assignments[name] for name in labels if name.startswith("mixed-")}
        self.assertEqual(mixed_splits, {"train", "validation", "test"})

    def test_session_splits_keep_a_mixed_training_session_when_only_two_exist(self) -> None:
        labels = {
            "clean-a": {0},
            "clean-b": {0},
            "mixed-a": {0, 1},
            "mixed-b": {0, 1},
        }
        assignments = assign_session_splits(labels, seed=530, session_labels=labels)
        mixed_splits = {assignments[name] for name in labels if name.startswith("mixed-")}
        self.assertEqual(mixed_splits, {"train", "validation"})

    @unittest.skipIf(np is None, "NumPy is an optional ML dependency")
    def test_csv_round_trip_and_logistic_training(self) -> None:
        examples = []
        for split, session in (("train", "train-a"), ("test", "test-a")):
            for index in range(20):
                label = index % 2
                base = 0.9 if label == 0 else 0.2
                features = tuple(
                    base + feature_index * 0.001 for feature_index in range(len(FEATURE_NAMES))
                )
                examples.append(
                    DriftExample(
                        session_id=session,
                        frame_id=index,
                        timestamp_s=index / 30.0,
                        split=split,
                        label=label,
                        features=features,
                    )
                )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            write_dataset(path, examples)
            loaded = read_dataset(path)
        self.assertEqual(loaded, examples)
        model = train_logistic_regression(loaded, epochs=800)
        test_metrics = evaluate_model(model, loaded, "test")
        self.assertEqual(test_metrics.samples, 20)
        self.assertEqual(test_metrics.accuracy, 1.0)
        self.assertEqual(test_metrics.f1, 1.0)

    def test_binary_metrics_reports_confusion_counts(self) -> None:
        metrics = binary_metrics([0, 0, 1, 1], [0, 1, 1, 0])
        self.assertEqual(metrics.true_positive, 1)
        self.assertEqual(metrics.true_negative, 1)
        self.assertEqual(metrics.false_positive, 1)
        self.assertEqual(metrics.false_negative, 1)
        self.assertEqual(metrics.accuracy, 0.5)

    @unittest.skipIf(np is None, "NumPy is an optional ML dependency")
    def test_clean_only_validation_calibrates_for_zero_false_positives(self) -> None:
        examples = []
        for index in range(10):
            label = index % 2
            base = 0.9 if label == 0 else 0.2
            examples.append(
                DriftExample(
                    session_id="train",
                    frame_id=index,
                    timestamp_s=float(index),
                    split="train",
                    label=label,
                    features=(base,) * len(FEATURE_NAMES),
                )
            )
        examples.append(
            DriftExample(
                session_id="validation",
                frame_id=20,
                timestamp_s=20.0,
                split="validation",
                label=0,
                features=(0.9,) * len(FEATURE_NAMES),
            )
        )
        model = train_logistic_regression(examples, epochs=200)
        metrics = evaluate_model(model, examples, "validation")
        self.assertGreaterEqual(model.threshold, 0.5)
        self.assertEqual(metrics.false_positive, 0)


if __name__ == "__main__":
    unittest.main()
