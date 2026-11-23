import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from laser_turret.detection.appearance import AppearanceReacquirer


@unittest.skipIf(cv2 is None or np is None, "vision dependencies are optional")
class AppearanceReacquirerTests(unittest.TestCase):
    def test_scores_selected_appearance_above_blank_region(self) -> None:
        random = np.random.default_rng(11)
        initial = np.zeros((180, 260, 3), dtype=np.uint8)
        initial[40:120, 30:80] = random.integers(0, 256, (80, 50, 3), dtype=np.uint8)
        reacquirer = AppearanceReacquirer(cv2, initial, (30, 40, 50, 80))

        exact = reacquirer.score_bbox(initial, (30, 40, 50, 80))
        blank = reacquirer.score_bbox(initial, (150, 40, 50, 80))

        self.assertIsNotNone(exact)
        self.assertIsNotNone(blank)
        self.assertGreater(exact.score, 0.95)
        self.assertLess(blank.score, exact.score)

    def test_requires_consistent_matches_and_rejects_blank_frame(self) -> None:
        random = np.random.default_rng(4)
        pattern = random.integers(0, 256, (60, 40, 3), dtype=np.uint8)
        initial = np.zeros((180, 260, 3), dtype=np.uint8)
        initial[50:110, 30:70] = pattern
        reacquirer = AppearanceReacquirer(
            cv2,
            initial,
            (30, 50, 40, 60),
            score_threshold=0.75,
            required_confirmations=3,
            template_scales=(1.0,),
            background_learning_frames=1,
            template_search_interval=1,
        )

        reacquirer.start_loss()
        reacquirer.note_scene_change()
        self.assertIsNone(reacquirer.search(np.zeros_like(initial)))

        moved = np.zeros_like(initial)
        moved[80:140, 150:190] = pattern
        self.assertIsNone(reacquirer.search(moved))
        self.assertIsNone(reacquirer.search(moved))
        candidate = reacquirer.search(moved)
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate.bbox, (149, 79, 42, 62))
        self.assertGreater(candidate.score, 0.85)
        self.assertEqual(candidate.source, "foreground_shape_histogram")

    def test_learns_first_stable_loss_frame_as_background(self) -> None:
        initial = np.zeros((120, 160, 3), dtype=np.uint8)
        initial[20:80, 20:50] = (30, 80, 200)
        reacquirer = AppearanceReacquirer(
            cv2,
            initial,
            (20, 20, 30, 60),
            background_learning_frames=1,
        )

        reacquirer.start_loss()
        self.assertIsNone(reacquirer.search(initial))
        self.assertEqual(reacquirer._background_samples, 1)
        reacquirer.note_scene_change()
        self.assertIsNone(reacquirer.search(np.zeros_like(initial)))
        self.assertEqual(reacquirer._background_samples, 1)

    def test_validates_configuration(self) -> None:
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            AppearanceReacquirer(cv2, frame, (0, 0, 20, 20), required_confirmations=0)
        with self.assertRaises(ValueError):
            AppearanceReacquirer(
                cv2, frame, (0, 0, 20, 20), foreground_score_threshold=1.1
            )
        with self.assertRaises(ValueError):
            AppearanceReacquirer(cv2, frame, (0, 0, 20, 20), template_search_interval=0)


if __name__ == "__main__":
    unittest.main()
