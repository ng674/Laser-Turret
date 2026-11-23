import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from laser_turret.detection.safety import PersonFaceSafetyGate


@unittest.skipIf(cv2 is None or np is None, "vision dependencies are optional")
class PersonFaceSafetyGateTests(unittest.TestCase):
    def test_blank_scene_allows_search(self) -> None:
        gate = PersonFaceSafetyGate(cv2)
        blank = np.zeros((180, 320, 3), dtype=np.uint8)
        observation = gate.inspect(blank)
        self.assertTrue(observation.automatic_reacquisition_allowed)
        self.assertEqual(observation.face_boxes, ())
        self.assertEqual(observation.motion_fraction, 0.0)

    def test_large_scene_change_blocks_search(self) -> None:
        gate = PersonFaceSafetyGate(cv2)
        blank = np.zeros((180, 320, 3), dtype=np.uint8)
        gate.inspect(blank)
        changed = blank.copy()
        changed[40:140, 80:200] = 255
        observation = gate.inspect(changed)
        self.assertFalse(observation.automatic_reacquisition_allowed)
        self.assertGreater(observation.motion_fraction, 0.02)


if __name__ == "__main__":
    unittest.main()
