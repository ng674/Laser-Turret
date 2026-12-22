"""Image-only calibration helpers and bounded pulse logic against fake interfaces."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from laser_turret.calibration.beam_observation import (
    find_red_flash,
    pulse_and_observe,
    register_rectangle,
    require_target_still,
)


class BeamObservationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.image = rng.integers(70, 150, (360, 640, 3), dtype=np.uint8)
        self.quad = np.array([[80, 40], [560, 40], [560, 320], [80, 320]], dtype=float)

    def test_registers_a_moved_plate_and_rejects_missing_texture(self):
        transform = np.array([[1.0, 0, 4.0], [0, 1.0, -3.0]])
        current = cv2.warpAffine(self.image, transform, (640, 360))
        quad, report = register_rectangle(self.image, current, self.quad)
        np.testing.assert_allclose(quad, self.quad + [4, -3], atol=0.5)
        self.assertGreaterEqual(report["inliers"], 15)
        with self.assertRaises(ValueError):
            register_rectangle(self.image, np.zeros_like(self.image), self.quad)
        self.assertLess(require_target_still(self.image, self.image, self.quad), 0.1)
        with self.assertRaises(ValueError):
            require_target_still(self.image, current, self.quad)

    def test_finds_persistent_red_flash_and_rejects_brightness_change_or_single_noise(self):
        frame = self.image.copy()
        cv2.circle(frame, (400, 200), 2, (60, 70, 255), -1)
        result = find_red_flash(self.image, [self.image, frame, frame, self.image], self.quad)
        np.testing.assert_allclose(result["pixel"], [400, 200], atol=1)
        self.assertIsNone(find_red_flash(self.image, [frame, self.image], self.quad))
        bright = np.clip(self.image.astype(float) + 25, 0, 255).astype(np.uint8)
        self.assertIsNone(find_red_flash(self.image, [bright, bright], self.quad))

    def test_one_pulse_always_disarms_and_stale_guard_cannot_pulse(self):
        clock = [10.0]
        light = Mock()

        def packet():
            clock[0] += 0.04
            return SimpleNamespace(received_monotonic_s=clock[0], image=self.image)

        frames = pulse_and_observe(light, packet, lambda _: None, clock=lambda: clock[0])
        self.assertGreaterEqual(len(frames), 2)
        light.pulse.assert_called_once()
        light.off.assert_called_once()
        light = Mock()

        def slow_guard(_):
            clock[0] += 0.2

        with self.assertRaisesRegex(RuntimeError, "stale"):
            pulse_and_observe(light, packet, slow_guard, clock=lambda: clock[0])
        light.arm.assert_not_called()
        light.pulse.assert_not_called()
        light = Mock()
        seen = [0]

        def fault_after_pulse(_):
            seen[0] += 1
            if seen[0] > 1:
                raise RuntimeError("scene changed")

        with self.assertRaisesRegex(RuntimeError, "scene changed"):
            pulse_and_observe(light, packet, fault_after_pulse, clock=lambda: clock[0])
        light.pulse.assert_called_once()
        light.off.assert_called_once()


class SmallTargetRegistrationTests(unittest.TestCase):
    def test_small_target_tracking_checks_reverse_consistency_and_motion_bounds(self):
        from laser_turret.calibration.beam_observation import _register_small_static_rectangle

        rng = np.random.default_rng(99)
        image = rng.integers(30, 220, (160, 200, 3), dtype=np.uint8)
        corners = np.array([[40, 30], [150, 30], [150, 130], [40, 130]], dtype=float)
        shifted = cv2.warpAffine(image, np.array([[1.0, 0, 2.0], [0, 1.0, -1.0]]), (200, 160))
        quad, report = _register_small_static_rectangle(image, shifted, corners)
        np.testing.assert_allclose(quad, corners + [2, -1], atol=0.5)
        self.assertGreaterEqual(report["inliers"], 15)
        with self.assertRaises(ValueError):
            _register_small_static_rectangle(np.zeros_like(image), shifted, corners)
        far = cv2.warpAffine(image, np.array([[1.0, 0, 20.0], [0, 1.0, 0]]), (200, 160))
        with self.assertRaises(ValueError):
            _register_small_static_rectangle(image, far, corners)
