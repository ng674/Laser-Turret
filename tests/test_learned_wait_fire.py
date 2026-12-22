import copy
import json
import math
import unittest
from pathlib import Path

import numpy as np

from laser_turret.turret.learned_wait_fire import WaitFireModel, feature_vector

ROOT = Path(__file__).resolve().parents[1]


class LearnedWaitFireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = WaitFireModel.load(ROOT / "config/models/handheld_wait_fire.json")

    def test_steady_tremor_moves_and_recent_relocation(self):
        tolerance = math.radians(1.5)
        tremor = [(i / 30, math.radians(0.4 if i % 2 else -0.4), 0) for i in range(11)]
        stable = feature_vector(tremor, (0, 0), math.radians(0.3), 0.6, tolerance, 0.8, 0.005)
        self.assertEqual(self.model.decide(stable).action, "FIRE")
        recent = feature_vector(tremor, (0, 0), math.radians(0.3), 0.1, tolerance, 0.8, 0.005)
        self.assertEqual(self.model.decide(recent).action, "WAIT")
        sweep = [(i / 30, math.radians(i * 0.5), 0) for i in range(11)]
        moving = feature_vector(sweep, (0, 0), math.radians(0.3), 0.6, tolerance, 0.8, 0.005)
        self.assertEqual(self.model.decide(moving).action, "WAIT")

    def test_invalid_inputs_wait_and_incompatible_models_fail_before_hardware(self):
        for row in (None, [math.nan] * 8, [0] * 7, [-1] * 8):
            self.assertEqual(self.model.decide(row).action, "WAIT")
        artifact = copy.deepcopy(self.model.artifact)
        artifact["acceptance"]["passed"] = False
        with self.assertRaises(ValueError):
            WaitFireModel(artifact)
        artifact = copy.deepcopy(self.model.artifact)
        artifact["features"] = list(reversed(artifact["features"]))
        with self.assertRaises(ValueError):
            WaitFireModel(artifact)
        artifact = copy.deepcopy(self.model.artifact)
        artifact["tree"]["feature"] = 999
        with self.assertRaises(ValueError):
            WaitFireModel(artifact)

    def test_saved_model_roundtrip_and_held_out_provenance(self):
        restored = WaitFireModel(json.loads(json.dumps(self.model.artifact)))
        x = np.array(
            [[0.2, 0.3, 0.7, 0.33, 10, 0.8, 2, 0.1], [0.2, 3, 0.7, 0.33, 10, 0.8, 80, 0.1]]
        )
        np.testing.assert_array_equal(restored.predict(x), self.model.predict(x))
        report = json.loads(
            (ROOT / "docs/verification/handheld_wait_fire_evaluation.json").read_text()
        )
        self.assertTrue(report["passed"])
        self.assertFalse(report["hardware_opened"])
        self.assertLess(report["training"]["seed_range"][1], report["validation"]["seed_range"][0])
        self.assertLess(
            report["validation"]["seed_range"][1], report["held_out_test_seed_range"][0]
        )
        self.assertEqual(self.model.sha256, report["model_sha256"])
