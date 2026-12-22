import math
import unittest
from pathlib import Path

from laser_turret.turret.firing_advisor import PPOFiringAdvisor


class FiringAdvisorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.advisor = PPOFiringAdvisor(Path(__file__).resolve().parents[1] / "models/skeet_ppo")

    def setUp(self):
        self.advisor.reset()

    def test_real_checkpoint_distinguishes_good_and_bad_alignment(self):
        good = self.advisor.observe((math.radians(0.3), 0), 0.9, 10, 0.005)
        self.assertEqual(good.action, "FIRE")
        self.assertGreater(good.probability_fire, 0.5)
        self.advisor.reset()
        bad = self.advisor.observe((math.radians(5), 0), 0.9, 10, 0.005)
        self.assertEqual(bad.action, "WAIT")

    def test_inputs_keep_simulation_units_and_timebase(self):
        self.advisor.observe((0, 0), 0.9, 10, 0.005)
        advice = self.advisor.observe((math.radians(0.3), 0), 0.9, 10.1, 0.005)
        self.assertAlmostEqual(advice.error_rate_deg_s, 3)
        self.assertAlmostEqual(advice.observation[1], 3 / 50, places=6)
        self.assertAlmostEqual(advice.observation[4], 0.1, places=6)
        self.assertEqual(len(advice.observation), 6)

    def test_invalid_observations_reset_state(self):
        for error, confidence, now, std in (
            ((math.nan, 0), 0.9, 10, 0.005),
            ((0, 0), 1.1, 10, 0.005),
            ((0, 0), 0.9, 10, -1),
        ):
            with self.assertRaises(ValueError):
                self.advisor.observe(error, confidence, now, std)
            self.assertIsNone(self.advisor.started_s)
        self.advisor.observe((0, 0), 0.9, 10, 0.005)
        with self.assertRaises(ValueError):
            self.advisor.observe((0, 0), 0.9, 10, 0.005)


class ShadowOutputIsolationTests(unittest.TestCase):
    def run_demo(self, *, model_action=None, baseline_ready=True):
        import importlib.util
        import json
        import os
        import sys
        import tempfile
        import time
        from contextlib import ExitStack
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np

        from laser_turret.tracking.single_target import BoundingBox
        from laser_turret.turret.config import LiveTurretConfig
        from laser_turret.turret.firing_advisor import FiringAdvice
        from laser_turret.turret.learned_wait_fire import WaitFireDecision
        from laser_turret.yolo_world import Detection

        path = Path(__file__).resolve().parents[1] / "scripts/manual_apple_aim.py"
        spec = importlib.util.spec_from_file_location("shadow_integration_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        packet = lambda *_a, **_k: SimpleNamespace(
            image=image.copy(), received_monotonic_s=time.monotonic()
        )
        detector = Mock()
        detector.detect.return_value = [Detection(BoundingBox(280, 140, 80, 80), 0.9, "apple")]
        geometry = Mock()
        geometry.locate.return_value = SimpleNamespace(
            point_m=np.array([0.46, 0, 0]), covariance=np.eye(3) * 0.00001
        )
        joints = Mock(enabled=True, limits=((-0.7, 0.7), (-0.4, 0.4)))
        joints.read.return_value = SimpleNamespace(pan_rad=0, tilt_rad=0)
        light = Mock()
        light.connect.return_value = {"max_manual_on_ms": 5000}
        light._exchange.return_value = {"gp0": 0, "armed": False}
        advisor = Mock(policy_sha256="verified-test-checkpoint")
        advisor.observe.return_value = FiringAdvice("FIRE", 0.99, (0, 0, 0.9, 1, 1, 0.1), 0)
        stability = Mock()
        stability.observe.return_value = True
        stability.centre.return_value = (0, 0)
        stability.samples = [(i / 30, 0, 0) for i in range(11)]
        learned_model = Mock(sha256="test-learned-model")
        learned_model.decide.return_value = WaitFireDecision(model_action or "WAIT", 1.0)
        cv = Mock()
        cv.waitKey.side_effect = [-1, -1, -1, -1, ord("q")]
        previous = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                os.chdir(folder)
                Path("runs/hardware_checks").mkdir(parents=True)
                replacements = {
                    "load_live_config": Mock(return_value=LiveTurretConfig()),
                    "build_geometry": Mock(return_value=geometry),
                    "load_axis_mappings": Mock(return_value=(None, None)),
                    "SerialPort": Mock(),
                    "PicoLight": Mock(return_value=light),
                    "UltralyticsYoloWorld": Mock(return_value=detector),
                    "open_camera": Mock(),
                    "initial_calibration_frame": packet,
                    "SupervisedJoints": Mock(return_value=joints),
                    "AimStability": Mock(return_value=stability),
                    "project_travel_outline": Mock(return_value=[]),
                    "eligible": Mock(return_value=baseline_ready),
                    "cv2": cv,
                }
                for name, value in replacements.items():
                    stack.enter_context(patch.object(module, name, value))
                stack.enter_context(
                    patch(
                        "laser_turret.turret.firing_advisor.PPOFiringAdvisor", return_value=advisor
                    )
                )
                stack.enter_context(
                    patch(
                        "laser_turret.turret.learned_wait_fire.WaitFireModel.load",
                        return_value=learned_model,
                    )
                )
                mode_args = (
                    ["--ppo-shadow"]
                    if model_action is None
                    else ["--wait-fire-model", "test-model.json"]
                )
                stack.enter_context(
                    patch.object(
                        sys,
                        "argv",
                        [
                            "demo",
                            "--execute",
                            *mode_args,
                            "--repeat-session",
                            "--continuous-seconds",
                            "2",
                            "--servo-port",
                            "motor-test",
                            "--pico-port",
                            "light-test",
                        ],
                    )
                )
                module.main()
                result = json.loads(
                    next(Path("runs/hardware_checks").glob("*/result.json")).read_text()
                )
                return result, light, joints
        finally:
            os.chdir(previous)

    def test_fire_proposal_with_ready_gate_never_arms_real_output(self):
        result, light, joints = self.run_demo()
        self.assertEqual(result["shadow_eligible_events"], 1)
        self.assertFalse(result["pulsed"])
        light.arm.assert_not_called()
        light.pulse.assert_not_called()
        light.heartbeat.assert_not_called()
        light._require.assert_not_called()
        self.assertTrue(all(call.args[0] == "STATUS" for call in light._exchange.call_args_list))
        light.off.assert_called()
        joints.command_observed.assert_called()

    def test_learned_wait_blocks_ready_baseline(self):
        result, light, _ = self.run_demo(model_action="WAIT")
        self.assertTrue(result["learned_firing"])
        self.assertFalse(result["pulsed"])
        light._require.assert_not_called()
        light.heartbeat.assert_not_called()

    def test_learned_fire_cannot_bypass_not_ready_gate(self):
        result, light, _ = self.run_demo(model_action="FIRE", baseline_ready=False)
        self.assertFalse(result["pulsed"])
        light._require.assert_not_called()

    def test_learned_fire_with_ready_gate_uses_two_second_command_then_off(self):
        result, light, _ = self.run_demo(model_action="FIRE")
        self.assertTrue(result["pulsed"])
        commands = [call.args[0] for call in light._exchange.call_args_list]
        self.assertIn("ARM_MANUAL", commands)
        self.assertIn("MANUAL_ON 2000", commands)
        self.assertNotIn("MANUAL_ON 5000", commands)
        light.off.assert_called()
