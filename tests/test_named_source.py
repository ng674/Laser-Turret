import io
import time
import unittest
from unittest.mock import patch

from laser_turret.detection.named_source import LatestFrameSource, select_camera_name


class NamedSourceTests(unittest.TestCase):
    def test_missing_or_ambiguous_c920_never_falls_back_to_facetime(self):
        for names in (["FaceTime HD Camera"], ["HD Pro Webcam C920"] * 2):
            with self.assertRaises(RuntimeError):
                select_camera_name("HD Pro Webcam C920", names)
        self.assertEqual(
            select_camera_name("HD Pro Webcam C920", ["FaceTime HD Camera", "HD Pro Webcam C920"]),
            "HD Pro Webcam C920",
        )

    def test_named_capture_uses_name_and_latest_frame_not_device_index(self):
        class Process:
            def __init__(self):
                self.stdout = io.BytesIO(bytes([1]) * 12 + bytes([2]) * 12 + bytes([3]) * 12)
                self.stderr = io.BytesIO()

            def poll(self):
                return 0

        process = Process()
        with (
            patch("laser_turret.detection.named_source.shutil.which", return_value="/TEST/ffmpeg"),
            patch(
                "laser_turret.detection.named_source.macos_camera_name",
                return_value="HD Pro Webcam C920",
            ),
            patch(
                "laser_turret.detection.named_source.subprocess.Popen", return_value=process
            ) as popen,
        ):
            source = LatestFrameSource(width=2, height=2, fps=30, camera_name="HD Pro Webcam C920")
            source._thread.join(timeout=1)
            packet = source.read()
            self.assertEqual(packet.frame_id, 2)
            self.assertTrue((packet.image == 3).all())
            self.assertEqual(source.dropped_frames, 2)
            args = popen.call_args.args[0]
            self.assertIn("HD Pro Webcam C920:none", args)
            self.assertEqual(args[args.index("-pixel_format") + 1], "nv12")
            self.assertGreaterEqual(time.monotonic(), packet.received_monotonic_s)
            source.close()


if __name__ == "__main__":
    unittest.main()
