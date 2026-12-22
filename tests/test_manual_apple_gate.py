import importlib.util
import math
import unittest
from pathlib import Path


class ManualAppleGateTests(unittest.TestCase):
    def test_rejects_stale_outside_unsettled_and_nonfinite_before_pulse(self):
        path = Path(__file__).resolve().parents[1] / "scripts/manual_apple_aim.py"
        spec = importlib.util.spec_from_file_location("manual_apple_aim_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        limits = ((-0.2, 0.2), (-0.1, 0.1))
        self.assertTrue(module.eligible((0, 0), limits, 0.04, 0.005, 0.08))
        for angles, age, error, settled in (
            ((0.3, 0), 0.04, 0.005, 0.7),
            ((0, 0), 0.2, 0.005, 0.7),
            ((0, 0), -0.1, 0.005, 0.7),
            ((0, 0), 0.04, 0.03, 0.7),
            ((0, 0), 0.04, 0.005, 0.02),
            ((math.nan, 0), 0.04, 0.005, 0.7),
        ):
            self.assertFalse(module.eligible(angles, limits, age, error, settled))

    def test_sequence_deadline_does_not_extend_on_repeated_pulses(self):
        path = Path(__file__).resolve().parents[1] / "scripts/manual_apple_aim.py"
        spec = importlib.util.spec_from_file_location("manual_sequence_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(module.within_test_window(100, None, 114.9, 5))
        self.assertFalse(module.within_test_window(100, None, 115, 5))
        self.assertTrue(module.within_test_window(100, 103, 107.9, 5))
        self.assertFalse(module.within_test_window(100, 103, 108, 5))
        self.assertFalse(module.within_test_window(100, 103, 102, 5))
        self.assertFalse(module.within_test_window(100, 103, 103, 0))
        self.assertFalse(module.within_test_window(100, 103, math.nan, 5))

    def test_clipped_apple_cannot_supply_size_based_aim(self):
        from laser_turret.tracking.single_target import BoundingBox

        path = Path(__file__).resolve().parents[1] / "scripts/manual_apple_aim.py"
        spec = importlib.util.spec_from_file_location("manual_clipped_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(module.full_box_visible(BoundingBox(300, 140, 120, 114), 640, 360))
        for box in (
            BoundingBox(306, 300, 114, 60),
            BoundingBox(0, 140, 80, 100),
            BoundingBox(600, 140, 40, 100),
            BoundingBox(300, 0, 100, 80),
        ):
            self.assertFalse(module.full_box_visible(box, 640, 360))

    def test_repeat_session_waits_for_new_position_and_keeps_session_deadline(self):
        path = Path(__file__).resolve().parents[1] / "scripts/manual_apple_aim.py"
        spec = importlib.util.spec_from_file_location("manual_repeat_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(module.moved_since_shot((0, 0), None))
        self.assertFalse(module.moved_since_shot((0, 0), (0, 0)))
        self.assertFalse(module.moved_since_shot((0.01, 0.01), (0, 0)))
        self.assertTrue(module.moved_since_shot((math.radians(3), 0), (0, 0)))
        self.assertFalse(module.moved_since_shot((math.nan, 0), (0, 0)))
        limits = ((-0.2, 0.2), (-0.1, 0.1))
        self.assertFalse(module.eligible((0, 0), limits, 0.04, 0.005, 0.2, minimum_settled_s=0.5))
        self.assertTrue(module.eligible((0, 0), limits, 0.04, 0.005, 0.5, minimum_settled_s=0.5))
        self.assertTrue(module.within_test_window(100, 103, 399.9, 0, session_s=300))
        self.assertFalse(module.within_test_window(100, 399, 400, 0, session_s=300))

    def test_small_hand_tremor_is_stable_but_a_sweep_is_not(self):
        path = Path(__file__).resolve().parents[1] / "scripts/manual_apple_aim.py"
        spec = importlib.util.spec_from_file_location("manual_tremor_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        tolerance = module.apple_alignment_allowance((0.46, 0, 0))
        self.assertAlmostEqual(math.degrees(tolerance), 1.5)
        stability = module.AimStability()
        accepted = []
        for index in range(16):
            # 0.9 degree jumps previously reset the per-frame 0.35 degree rule.
            goal = (math.radians(0.45 if index % 2 else -0.45), math.radians(0.25))
            accepted.append(stability.observe(goal, index / 30, tolerance))
        self.assertTrue(all(accepted[-4:]))
        self.assertLess(abs(stability.centre()[0]), math.radians(0.1))
        self.assertTrue(
            module.eligible(
                (0, 0),
                ((-0.2, 0.2), (-0.1, 0.1)),
                0.04,
                math.radians(1.1),
                0.4,
                minimum_settled_s=0.35,
                max_error_rad=tolerance,
            )
        )
        stability.clear()
        for index in range(16):
            stable = stability.observe((math.radians(index * 0.5), 0), index / 30, tolerance)
        self.assertFalse(stable)
        self.assertFalse(stability.observe((math.nan, 0), 1, tolerance))
        self.assertEqual(len(stability.samples), 0)
        self.assertLess(module.apple_alignment_allowance((3, 0, 0)), tolerance)
        self.assertEqual(module.apple_alignment_allowance((math.nan, 0, 0)), 0)
        self.assertFalse(
            module.eligible(
                (0, 0),
                ((-0.2, 0.2), (-0.1, 0.1)),
                0.04,
                math.radians(2),
                0.4,
                minimum_settled_s=0.35,
                max_error_rad=tolerance,
            )
        )
