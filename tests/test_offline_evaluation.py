import random
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

from laser_turret.offline_perception.config import EvaluationSettings
from laser_turret.offline_perception.datasets import GroundTruthFrame
from laser_turret.offline_perception.evaluate import (
    bbox_iou,
    evaluate_session,
    lowest_iou_frames,
    summarize,
)
from laser_turret.offline_perception.records import OfflinePrediction, ProcessingStatus
from laser_turret.tracking.single_target import BoundingBox

BOX = BoundingBox(0.0, 0.0, 10.0, 10.0)
SHIFTED = BoundingBox(5.0, 0.0, 10.0, 10.0)


def _success(frame: int, bbox: BoundingBox = BOX, **extra: object) -> OfflinePrediction:
    values: dict[str, object] = {
        "session_id": "s",
        "frame_index": frame,
        "source_timestamp_s": frame / 30,
        "backend": "fake",
        "model_revision": "r",
        "status": ProcessingStatus.SUCCESS,
        "processing_duration_s": 0.010,
        "bbox": bbox,
        "instance_id": 1,
    }
    values.update(extra)
    return OfflinePrediction(**values)  # type: ignore[arg-type]


def _missing(frame: int, duration: float | None = 0.010) -> OfflinePrediction:
    return OfflinePrediction(
        "s", frame, frame / 30, "fake", "r", ProcessingStatus.MISSING, duration
    )


def _truth(*frames: int, mask: bool = False) -> dict[int, GroundTruthFrame]:
    return {
        frame: GroundTruthFrame(frame, BOX, Path(f"gt/{frame}.png") if mask else None)
        for frame in frames
    }


def _evaluate(predictions, ground_truth, **overrides):
    values = {
        "session_id": "s",
        "split": "test",
        "backend": "fake",
        "produces_masks": False,
        "predictions": predictions,
        "ground_truth": ground_truth,
        "prompt_frame_index": 10,
        "settings": EvaluationSettings(),
    }
    values.update(overrides)
    return evaluate_session(**values)


class BoxMetricTests(unittest.TestCase):
    def test_bbox_iou(self) -> None:
        self.assertAlmostEqual(bbox_iou(BOX, BOX), 1.0)
        self.assertAlmostEqual(bbox_iou(BOX, SHIFTED), 50.0 / 150.0)
        self.assertEqual(bbox_iou(BOX, BoundingBox(20.0, 20.0, 5.0, 5.0)), 0.0)

    def test_scores_only_annotated_frames_inside_the_window(self) -> None:
        predictions = [
            _success(10),
            _success(11),
            _success(12),
            _missing(14),
            _success(16, SHIFTED),
            _success(18),
        ]
        evaluation = _evaluate(
            predictions, _truth(5, 10, 12, 14, 16, 20), last_frame_index=18
        )
        self.assertEqual(evaluation.excluded_before_prompt, 1)
        self.assertEqual(evaluation.excluded_prompt_frame, 1)
        self.assertEqual(evaluation.excluded_after_window, 1)
        self.assertEqual([score.frame_index for score in evaluation.frames], [12, 14, 16])
        self.assertEqual(evaluation.covered_frames, 2)
        ious = [score.bbox_iou for score in evaluation.frames]
        self.assertAlmostEqual(ious[0], 1.0)
        self.assertEqual(ious[1], 0.0)
        self.assertAlmostEqual(ious[2], 1.0 / 3.0)
        self.assertEqual(
            [score.identity_consistent for score in evaluation.frames], [True, None, False]
        )
        self.assertAlmostEqual(evaluation.frames[2].center_error_px or 0.0, 5.0)
        self.assertEqual(evaluation.status_counts["success"], 5)
        self.assertEqual(evaluation.status_counts["missing"], 1)
        self.assertEqual(evaluation.status_counts["failure"], 0)

    def test_annotations_without_a_record_count_as_misses(self) -> None:
        evaluation = _evaluate([_success(10)], _truth(12))
        self.assertEqual(evaluation.evaluated_frames, 1)
        self.assertFalse(evaluation.frames[0].has_prediction)
        self.assertEqual(evaluation.frames[0].bbox_iou, 0.0)

    def test_prompt_frame_can_be_scored_when_configured(self) -> None:
        evaluation = _evaluate(
            [_success(10)],
            _truth(10),
            settings=EvaluationSettings(exclude_prompt_frame=False),
        )
        self.assertEqual(evaluation.excluded_prompt_frame, 0)
        self.assertEqual(evaluation.evaluated_frames, 1)

    def test_timing_excludes_the_prompt_frame_and_uncomputed_frames(self) -> None:
        predictions = [
            _success(10, processing_duration_s=2.0),
            _success(11, processing_duration_s=0.020),
            _missing(12, duration=None),
        ]
        evaluation = _evaluate(predictions, {})
        self.assertEqual(evaluation.processing_durations_ms, (20.0,))

    def test_instance_switches_break_identity_consistency(self) -> None:
        predictions = [_success(10), _success(11), _success(12, instance_id=2)]
        evaluation = _evaluate(predictions, _truth(11, 12))
        self.assertEqual(evaluation.identity_switches, 1)
        self.assertEqual(
            [score.identity_consistent for score in evaluation.frames], [True, False]
        )

    def test_rejects_duplicate_frames(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            _evaluate([_success(11), _success(11)], {})

    def test_box_tracker_has_no_mask_metrics(self) -> None:
        evaluation = _evaluate(
            [_success(10), _success(12)],
            _truth(12, mask=True),
            truth_mask=lambda truth: None,
        )
        self.assertIsNone(evaluation.frames[0].mask_iou)
        self.assertIsNone(evaluation.frames[0].boundary_f)

    def test_summary_pools_frames_by_split_and_backend(self) -> None:
        first = _evaluate([_success(10), _success(12)], _truth(12), session_id="a")
        second = _evaluate([_success(10), _missing(12)], _truth(12), session_id="b")
        other_split = _evaluate([_success(10)], _truth(12), session_id="c", split="train")
        summaries = summarize([first, second, other_split])
        self.assertEqual([(s.split, s.backend) for s in summaries], [("train", "fake"), ("test", "fake")])
        test = summaries[1]
        self.assertEqual(test.sessions, 2)
        self.assertEqual(test.evaluated_frames, 2)
        self.assertAlmostEqual(test.annotation_coverage or 0.0, 0.5)
        self.assertAlmostEqual(test.bbox_success_rate or 0.0, 0.5)
        self.assertAlmostEqual(test.identity_consistency or 0.0, 1.0)
        self.assertEqual(test.status_counts["success"], 3)
        self.assertEqual(test.processing_ms.count, 2)
        self.assertAlmostEqual(test.inference_fps or 0.0, 100.0)
        self.assertIsNone(test.mask_iou)

        worst = lowest_iou_frames([first, second], limit=1)
        self.assertEqual(worst["fake"], [("b", 12, 0.0, False)])


@unittest.skipIf(np is None, "NumPy is not installed")
class MaskMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        from laser_turret.offline_perception import masks

        self.masks = masks

    def _square(self, x: int, y: int, size: int = 20, shape=(64, 64)):
        mask = np.zeros(shape, dtype=bool)
        mask[y : y + size, x : x + size] = True
        return mask

    def test_mask_bbox(self) -> None:
        self.assertEqual(
            self.masks.mask_bbox(self._square(5, 7, 10)), BoundingBox(5.0, 7.0, 10.0, 10.0)
        )
        self.assertIsNone(self.masks.mask_bbox(np.zeros((8, 8), dtype=bool)))

    def test_mask_iou(self) -> None:
        square = self._square(10, 10)
        self.assertEqual(self.masks.mask_iou(square, square), 1.0)
        self.assertEqual(self.masks.mask_iou(square, self._square(40, 40, 10)), 0.0)
        self.assertAlmostEqual(
            self.masks.mask_iou(square, self._square(20, 10)), 200.0 / 600.0
        )
        empty = np.zeros((64, 64), dtype=bool)
        self.assertEqual(self.masks.mask_iou(empty, empty), 1.0)
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            self.masks.mask_iou(square, np.zeros((8, 8), dtype=bool))

    def test_boundary_f_score(self) -> None:
        square = self._square(10, 10)
        self.assertEqual(self.masks.boundary_f_score(square, square), 1.0)
        # 64x64 diagonal with a 0.008 fraction rounds up to a 1 px tolerance.
        self.assertEqual(self.masks.boundary_f_score(square, self._square(11, 10)), 1.0)
        self.assertLess(self.masks.boundary_f_score(square, self._square(14, 10)), 1.0)
        self.assertEqual(self.masks.boundary_f_score(square, self._square(40, 40, 10)), 0.0)
        empty = np.zeros((64, 64), dtype=bool)
        self.assertEqual(self.masks.boundary_f_score(empty, empty), 1.0)
        self.assertEqual(self.masks.boundary_f_score(square, empty), 0.0)

    def test_disk_dilation_matches_brute_force(self) -> None:
        generator = random.Random(530)
        mask = np.array(
            [[generator.random() < 0.03 for _ in range(37)] for _ in range(29)], dtype=bool
        )
        for radius in (1, 2, 4, 7):
            expected = np.zeros_like(mask)
            for y, x in zip(*np.nonzero(mask)):
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if dx * dx + dy * dy <= radius * radius:
                            yy, xx = y + dy, x + dx
                            if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1]:
                                expected[yy, xx] = True
            with self.subTest(radius=radius):
                np.testing.assert_array_equal(self.masks._dilate_disk(mask, radius), expected)

    def test_session_mask_metrics_use_loaded_masks(self) -> None:
        truth_masks = {Path("gt/12.png"): self._square(10, 10), Path("gt/14.png"): self._square(10, 10)}
        predicted_masks = {"masks/000012.png": self._square(10, 10)}
        predictions = [
            _success(10, mask_ref="masks/000010.png"),
            _success(12, mask_ref="masks/000012.png"),
            _missing(14),
        ]
        evaluation = _evaluate(
            predictions,
            _truth(12, 14, mask=True),
            produces_masks=True,
            prediction_mask=lambda prediction: predicted_masks[prediction.mask_ref],
            truth_mask=lambda truth: truth_masks[truth.mask_path],
        )
        self.assertEqual([s.mask_iou for s in evaluation.frames], [1.0, 0.0])
        self.assertEqual([s.boundary_f for s in evaluation.frames], [1.0, 0.0])
        summary = summarize([evaluation])[0]
        self.assertEqual(summary.mask_frames, 2)
        self.assertAlmostEqual(summary.mask_iou.mean or 0.0, 0.5)


if __name__ == "__main__":
    unittest.main()
