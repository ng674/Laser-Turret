"""Calibration can use exactly the named C920 backend used by the live agent."""

import unittest
from unittest.mock import Mock, patch

from laser_turret.calibration.capture import (
    build_parser,
    initial_calibration_frame,
    open_calibration_camera,
)


class CalibrationSourceTests(unittest.TestCase):
    def test_named_camera_uses_live_backend_and_resolution_without_index_fallback(self):
        args = build_parser().parse_args(
            [
                "--camera-name",
                "HD Pro Webcam C920",
                "--width",
                "640",
                "--height",
                "360",
                "--fps",
                "30",
            ]
        )
        with (
            patch("laser_turret.detection.named_source.LatestFrameSource") as source,
            patch("laser_turret.calibration.capture.OpenCVCameraSource") as index_source,
        ):
            self.assertIs(open_calibration_camera(args), source.return_value)
            source.assert_called_once_with(
                width=640, height=360, fps=30.0, camera_name="HD Pro Webcam C920"
            )
            index_source.assert_not_called()
            source.side_effect = RuntimeError("C920 missing")
            with self.assertRaisesRegex(RuntimeError, "C920 missing"):
                open_calibration_camera(args)
            index_source.assert_not_called()

    def test_named_capture_can_warm_up_without_ending_the_session(self):
        frame = object()
        source = Mock()
        source.read.side_effect = [None, None, frame]
        result = initial_calibration_frame(source, clock=lambda: 0.0, sleep=lambda _: None)
        self.assertIs(result, frame)
        self.assertEqual(source.read.call_count, 3)
        source.read.side_effect = None
        source.read.return_value = None
        clock = iter([0.0, 11.0])
        with self.assertRaisesRegex(RuntimeError, "initial calibration frame"):
            initial_calibration_frame(source, clock=lambda: next(clock), sleep=lambda _: None)

    def test_explicit_index_workflow_is_preserved(self):
        args = build_parser().parse_args(["--camera", "2"])
        with patch("laser_turret.calibration.capture.OpenCVCameraSource") as source:
            self.assertIs(open_calibration_camera(args), source.return_value)
            source.assert_called_once_with(2, width=1280, height=720, frames_per_second=30.0)


class CalibrationResumeTests(unittest.TestCase):
    def test_matching_session_reuses_frames_and_rejects_wrong_geometry_or_paths(self):
        import json
        import tempfile
        from pathlib import Path

        import numpy as np

        from laser_turret.calibration.capture import load_resume_views

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            previous = root / "previous"
            (previous / "frames").mkdir(parents=True)
            (previous / "frames" / "view_000.png").write_bytes(b"test-image")
            destination = root / "new"
            destination.mkdir()
            args = build_parser().parse_args(
                [
                    "--camera-name",
                    "HD Pro Webcam C920",
                    "--width",
                    "640",
                    "--height",
                    "360",
                    "--square-mm",
                    "21",
                    "--resume-session",
                    str(previous),
                ]
            )
            metadata = {
                "camera_name": args.camera_name,
                "camera_index": None,
                "requested_size": [640, 360],
                "actual_size": [640, 360],
                "pattern": [9, 6],
                "square_size_mm": 21,
                "accepted_frames": ["view_000.png"],
            }
            path = previous / "session.json"
            path.write_text(json.dumps(metadata))
            cv2 = Mock()
            cv2.CALIB_CB_EXHAUSTIVE, cv2.CALIB_CB_ACCURACY = 1, 2
            cv2.imread.return_value = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.findChessboardCornersSB.return_value = (True, np.zeros((54, 1, 2)))
            points, frames = load_resume_views(args, destination, cv2)
            self.assertEqual(len(points), 1)
            self.assertEqual(frames[0].read_bytes(), b"test-image")
            for key, value in [
                ("square_size_mm", 20),
                ("camera_name", "FaceTime"),
                ("actual_size", [1280, 720]),
                ("accepted_frames", ["../../other.png"]),
            ]:
                with self.subTest(key=key):
                    path.write_text(json.dumps({**metadata, key: value}))
                    with self.assertRaises(ValueError):
                        load_resume_views(args, destination, cv2)
