import unittest

from laser_turret.detection.frame_source import CaptureRateMonitor


class CaptureRateMonitorTests(unittest.TestCase):
    def test_reports_rate_from_monotonic_timestamps(self) -> None:
        monitor = CaptureRateMonitor(window_size=4)
        for timestamp in (0.0, 0.1, 0.2, 0.3):
            monitor.add(timestamp)
        self.assertAlmostEqual(monitor.frames_per_second or 0.0, 10.0)

    def test_rejects_nonmonotonic_timestamps(self) -> None:
        monitor = CaptureRateMonitor()
        monitor.add(1.0)
        with self.assertRaises(ValueError):
            monitor.add(0.5)

    def test_reset_discards_old_timestamps(self) -> None:
        monitor = CaptureRateMonitor()
        monitor.add(0.0)
        monitor.add(0.1)
        monitor.reset()
        self.assertIsNone(monitor.frames_per_second)
        self.assertEqual(monitor.sample_count, 0)


if __name__ == "__main__":
    unittest.main()
