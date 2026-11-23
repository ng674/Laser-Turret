import unittest

from laser_turret.detection.live_tracker import (
    _bbox_visible_fraction,
    _full_resolution_bbox,
    _record_sample,
    _tracker_bbox,
)
from laser_turret.tracking.single_target import BoundingBox, SingleTargetEstimator


class TrackerCoordinateScalingTests(unittest.TestCase):
    def test_round_trip_between_full_and_working_resolution(self) -> None:
        full = BoundingBox(100.0, 50.0, 200.0, 120.0)
        working = _tracker_bbox(full, 0.5)
        self.assertEqual(working, (50, 25, 100, 60))
        self.assertEqual(_full_resolution_bbox(working, 0.5), full)

    def test_rejects_invalid_scale(self) -> None:
        with self.assertRaises(ValueError):
            _tracker_bbox(BoundingBox(0.0, 0.0, 10.0, 10.0), 0.0)

    def test_preview_selection_scales_to_full_resolution(self) -> None:
        preview_selection = (100, 50, 80, 120)
        self.assertEqual(
            _full_resolution_bbox(preview_selection, 0.5),
            BoundingBox(200.0, 100.0, 160.0, 240.0),
        )

    def test_visible_fraction_detects_edge_drift(self) -> None:
        class Frame:
            shape = (360, 640, 3)

        frame = Frame()
        self.assertEqual(_bbox_visible_fraction(frame, (10, 20, 100, 200)), 1.0)
        self.assertAlmostEqual(_bbox_visible_fraction(frame, (590, 20, 100, 200)), 0.5)
        self.assertEqual(_bbox_visible_fraction(frame, (700, 20, 100, 200)), 0.0)
        self.assertEqual(_bbox_visible_fraction(frame, (10, 20, 0, 200)), 0.0)


class SampleSinkTests(unittest.TestCase):
    def test_record_sample_forwards_exact_sample_to_integration_sink(self) -> None:
        recorded = []
        forwarded = []

        class Recorder:
            def write_sample(self, sample: object) -> None:
                recorded.append(sample)

        sample = SingleTargetEstimator("bottle").initialize(BoundingBox(10, 20, 30, 40), 0.0, 1)
        _record_sample(Recorder(), sample, forwarded.append)
        self.assertEqual(recorded, [sample])
        self.assertEqual(forwarded, [sample])


if __name__ == "__main__":
    unittest.main()
