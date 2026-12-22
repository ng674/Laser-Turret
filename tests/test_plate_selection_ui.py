"""Headless UI events: fourth click saves, cancellation retains useful diagnostics."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from laser_turret.integration.vision_sim import CameraIntrinsics

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "plate_selection_script", ROOT / "scripts/locate_alignment_plate.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PlateSelectionUITests(unittest.TestCase):
    def run_events(self, folder, *, reject=False):
        output = Path(folder) / "pose.json"
        calibration = Path(folder) / "intrinsics.json"
        calibration.write_text("{}")
        config = SimpleNamespace(
            camera=SimpleNamespace(device_name="HD Pro Webcam C920", intrinsics=str(calibration))
        )
        callbacks = {}
        camera = Mock()
        packet = SimpleNamespace(image=np.zeros((360, 640, 3), dtype=np.uint8))
        called = False

        def key(_):
            nonlocal called
            if not called:
                called = True
                for x, y in [(120, 140), (750, 140), (750, 560), (120, 560)]:
                    callbacks["mouse"](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
                return -1  # no Enter key
            return ord("q")

        fit = Mock()
        if reject:
            fit.side_effect = ValueError("check clipped corners")
        else:
            fit.return_value.to_dict.return_value = {"width_m": 0.44, "height_m": 0.335}
        with (
            patch(
                "sys.argv",
                ["plate", "--width-cm", "44", "--height-cm", "33.5", "--output", str(output)],
            ),
            patch.object(module, "load_live_config", return_value=config),
            patch.object(
                module,
                "build_intrinsics",
                return_value=CameraIntrinsics.from_horizontal_fov(640, 360, 66.6),
            ),
            patch.object(module, "open_camera", return_value=camera),
            patch.object(module, "initial_calibration_frame", return_value=packet),
            patch.object(module, "fit_rectangular_target", fit),
            patch.object(cv2, "namedWindow"),
            patch.object(cv2, "imshow"),
            patch.object(cv2, "destroyAllWindows"),
            patch.object(
                cv2, "setMouseCallback", side_effect=lambda _, fn: callbacks.update(mouse=fn)
            ),
            patch.object(cv2, "waitKey", side_effect=key),
        ):
            code = module.main()
        camera.close.assert_called_once()
        return code, output, json.loads(output.with_name("pose_selection.json").read_text()), fit

    def test_fourth_click_saves_without_enter(self):
        with tempfile.TemporaryDirectory() as folder:
            code, output, state, fit = self.run_events(folder)
            self.assertEqual(code, 0)
            self.assertTrue(output.exists())
            self.assertEqual(state["status"], "accepted")
            np.testing.assert_allclose(
                fit.call_args.args[0], [[80, 40], [500, 40], [500, 320], [80, 320]]
            )
            self.assertIsNone(state["last_error"])

    def test_rejected_selection_and_reason_survive_cancel(self):
        with tempfile.TemporaryDirectory() as folder:
            code, output, state, fit = self.run_events(folder, reject=True)
            self.assertEqual(code, 2)
            self.assertFalse(output.exists())
            self.assertEqual(state["status"], "cancelled")
            self.assertEqual(state["last_error"], "check clipped corners")
            self.assertEqual(len(state["corners_px"]), 4)
            fit.assert_called_once()
