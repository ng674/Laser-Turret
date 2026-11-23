import unittest

from laser_turret.evaluation.tracking_metrics import evaluate_tracking


class TrackingMetricsTests(unittest.TestCase):
    def test_reports_latency_offsets_and_loss_events(self) -> None:
        samples = [
            {
                "timestamp_s": 0.0,
                "state": "tracking",
                "measured_x": 0.0,
                "measured_y": 0.0,
                "aim_x": 0.0,
                "aim_y": 0.0,
                "filtered_x": 0.0,
                "filtered_y": 0.0,
                "processing_latency_ms": 4.0,
                "frame_id": 1,
                "bbox": {"x": -5.0, "y": -5.0, "width": 10.0, "height": 10.0},
            },
            {
                "timestamp_s": 0.1,
                "state": "tracking",
                "measured_x": 10.0,
                "measured_y": 0.0,
                "aim_x": 10.0,
                "aim_y": 0.0,
                "filtered_x": 8.0,
                "filtered_y": 0.0,
                "processing_latency_ms": 6.0,
                "frame_id": 2,
                "bbox": {"x": 5.0, "y": -5.0, "width": 10.0, "height": 10.0},
            },
            {
                "timestamp_s": 0.2,
                "state": "lost",
                "measured_x": None,
                "measured_y": None,
                "aim_x": None,
                "aim_y": None,
                "filtered_x": 16.0,
                "filtered_y": 0.0,
                "processing_latency_ms": 5.0,
                "frame_id": 3,
                "bbox": None,
            },
            {
                "timestamp_s": 0.3,
                "state": "reacquired",
                "measured_x": 20.0,
                "measured_y": 0.0,
                "aim_x": 20.0,
                "aim_y": 0.0,
                "filtered_x": 20.0,
                "filtered_y": 0.0,
                "processing_latency_ms": None,
                "frame_id": 4,
                "bbox": {"x": 15.0, "y": -5.0, "width": 10.0, "height": 10.0},
            },
        ]
        ground_truth = {
            1: {
                "bbox": {"x": -5.0, "y": -5.0, "width": 10.0, "height": 10.0}
            },
            2: {
                "bbox": {"x": 6.0, "y": -5.0, "width": 10.0, "height": 10.0}
            },
            3: {
                "bbox": {"x": 15.0, "y": -5.0, "width": 10.0, "height": 10.0}
            },
        }
        report = evaluate_tracking(samples, ground_truth, stationary_window_s=0.1)
        self.assertEqual(report.samples, 4)
        self.assertEqual(report.lost_samples, 1)
        self.assertEqual(report.loss_events, 1)
        self.assertAlmostEqual(report.effective_sample_fps or 0.0, 10.0)
        self.assertAlmostEqual(report.median_interval_fps or 0.0, 10.0)
        self.assertEqual(report.reacquisition_events, 1)
        self.assertAlmostEqual(report.reacquisition_time_ms.median or 0.0, 100.0)
        self.assertEqual(report.processing_latency_ms.median, 5.0)
        self.assertEqual(report.aim_offset_px.maximum, 0.0)
        self.assertEqual(report.filter_offset_px.maximum, 2.0)
        self.assertEqual(report.ground_truth_frames, 3)
        self.assertAlmostEqual(report.aim_center_error_px.maximum or 0.0, 1.0)
        self.assertAlmostEqual(report.bbox_iou.maximum or 0.0, 1.0)
        self.assertAlmostEqual(report.bbox_success_rate_iou_50 or 0.0, 2 / 3)
        self.assertEqual(report.stationary_samples, 2)
        self.assertIsNotNone(report.stationary_aim_jitter_px.median)

    def test_rejects_empty_and_nonmonotonic_samples(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_tracking([])
        with self.assertRaises(ValueError):
            evaluate_tracking(
                [
                    {"timestamp_s": 1.0, "state": "tracking"},
                    {"timestamp_s": 0.0, "state": "tracking"},
                ]
            )


if __name__ == "__main__":
    unittest.main()
