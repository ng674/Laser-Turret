import json
import math
import tempfile
import unittest
from pathlib import Path

from laser_turret.offline_perception.records import (
    PREDICTION_SCHEMA,
    OfflinePrediction,
    ProcessingStatus,
    read_predictions,
    write_predictions,
)
from laser_turret.tracking.single_target import BoundingBox


def _prediction(**overrides: object) -> OfflinePrediction:
    values: dict[str, object] = {
        "session_id": "session-a",
        "frame_index": 3,
        "source_timestamp_s": 0.1,
        "backend": "yolo_world",
        "model_revision": "abc123",
        "status": ProcessingStatus.SUCCESS,
        "processing_duration_s": 0.02,
        "bbox": BoundingBox(1.0, 2.0, 3.0, 4.0),
        "mask_ref": "masks/000003.png",
        "mask_area_px": 10,
        "instance_id": 1,
        "confidence": 0.9,
        "annotation_ref": "ground_truth.jsonl#frame_id=3",
    }
    values.update(overrides)
    return OfflinePrediction(**values)  # type: ignore[arg-type]


class OfflineRecordTests(unittest.TestCase):
    def test_round_trip_through_jsonl(self) -> None:
        predictions = [
            _prediction(),
            _prediction(
                frame_index=4,
                status=ProcessingStatus.MISSING,
                bbox=None,
                mask_ref=None,
                mask_area_px=None,
                instance_id=None,
                confidence=0.2,
            ),
            _prediction(
                frame_index=5,
                status=ProcessingStatus.FAILURE,
                bbox=None,
                mask_ref=None,
                mask_area_px=None,
                instance_id=None,
                confidence=None,
                error="RuntimeError: out of memory",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            self.assertEqual(write_predictions(path, predictions), 3)
            first_line = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(first_line["schema"], PREDICTION_SCHEMA)
            self.assertEqual(read_predictions(path), predictions)

    def test_write_refuses_to_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            write_predictions(path, [_prediction()])
            with self.assertRaises(FileExistsError):
                write_predictions(path, [_prediction()])

    def test_parsing_rejects_unexpected_fields_such_as_aim_points(self) -> None:
        record = _prediction().to_record()
        record["aim_x"] = 10.0
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            OfflinePrediction.from_record(record)

    def test_parsing_rejects_live_tracker_samples(self) -> None:
        live_sample = {
            "event": "target_sample",
            "frame_id": 3,
            "timestamp_s": 0.1,
            "aim_x": 1.0,
            "aim_y": 2.0,
        }
        with self.assertRaisesRegex(ValueError, "not an offline prediction record"):
            OfflinePrediction.from_record(live_sample)

    def test_status_is_parsed_from_its_string_value(self) -> None:
        record = _prediction(
            status=ProcessingStatus.MISSING,
            bbox=None,
            mask_ref=None,
            mask_area_px=None,
            instance_id=None,
        ).to_record()
        self.assertEqual(record["status"], "missing")
        self.assertIs(OfflinePrediction.from_record(record).status, ProcessingStatus.MISSING)

    def test_success_requires_a_box_or_mask(self) -> None:
        with self.assertRaisesRegex(ValueError, "needs a bounding box or a mask"):
            _prediction(bbox=None, mask_ref=None, mask_area_px=None)
        mask_only = _prediction(bbox=None)
        self.assertIsNone(mask_only.bbox)

    def test_only_successes_carry_outputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "only successful predictions"):
            _prediction(status=ProcessingStatus.MISSING, mask_ref=None, mask_area_px=None)

    def test_failures_must_explain_and_only_failures_carry_errors(self) -> None:
        empty = {"bbox": None, "mask_ref": None, "mask_area_px": None, "instance_id": None}
        with self.assertRaisesRegex(ValueError, "describe the error"):
            _prediction(status=ProcessingStatus.FAILURE, **empty)
        with self.assertRaisesRegex(ValueError, "only failure records"):
            _prediction(error="unexpected")

    def test_mask_reference_must_stay_inside_the_run_directory(self) -> None:
        for reference in ("../outside.png", "/tmp/mask.png"):
            with self.assertRaisesRegex(ValueError, "relative path"):
                _prediction(mask_ref=reference)

    def test_rejects_invalid_numbers(self) -> None:
        for overrides in (
            {"frame_index": -1},
            {"source_timestamp_s": math.nan},
            {"source_timestamp_s": -0.5},
            {"processing_duration_s": -0.1},
            {"confidence": 1.5},
            {"mask_area_px": -1},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                _prediction(**overrides)


if __name__ == "__main__":
    unittest.main()
