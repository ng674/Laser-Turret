import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

TRAIN_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("numpy", "gymnasium", "torch")
)

if TRAIN_AVAILABLE:
    import torch

    from laser_turret.control.skeet_envs import (
        FIRE_ACTION,
        HOLD_ACTION,
        EpisodeConfig,
        PidTracker,
        SkeetEpisode,
    )
    from laser_turret.control.skeet_train import (
        ExperimentConfig,
        NeverFire,
        RuleFiring,
        load_config,
        main,
        run_engagement,
        summarize,
    )

REPOSITORY = Path(__file__).resolve().parents[1]
SMALL_CONFIG = """
[tracker_ppo]
total_steps = 256
rollout_steps = 128
minibatch_size = 32
epochs = 1

[firing_ppo]
total_steps = 256
rollout_steps = 128
minibatch_size = 32
epochs = 1

[evaluation]
episodes = 3
tuning_episodes = 2
pid_lead_candidates_s = [0.0, 0.2]
rule_consecutive_candidates = [1, 2]
"""


class AlwaysFire:
    def reset(self) -> None:
        return None

    def decide(self, episode: "SkeetEpisode") -> int:
        return FIRE_ACTION


@unittest.skipUnless(TRAIN_AVAILABLE, "numpy, gymnasium, and torch are optional dependencies")
class ConfigTests(unittest.TestCase):
    def test_checked_in_config_matches_code_defaults(self) -> None:
        loaded = load_config(REPOSITORY / "config" / "skeet_ppo.toml")
        self.assertEqual(loaded.to_dict(), ExperimentConfig().to_dict())

    def test_unknown_sections_and_keys_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            for text in (
                "[surprise]\nx = 1\n",
                "[episode]\nmax_step = 5\n",
                "[evaluation]\nfoo = 1\n",
            ):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_overrides_reach_nested_world_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.toml"
            path.write_text(
                "[sensor]\ndetection_probability = 0.5\n[launch]\nrange_m = [5.0, 6.0]\n"
                "[tracker_ppo]\nhidden_sizes = [32, 32]\n",
                encoding="utf-8",
            )
            config = load_config(path)
        self.assertEqual(config.episode.world.sensor.detection_probability, 0.5)
        self.assertEqual(config.episode.world.launch.range_m, (5.0, 6.0))
        self.assertEqual(config.tracker_ppo.hidden_sizes, (32, 32))


@unittest.skipUnless(TRAIN_AVAILABLE, "numpy, gymnasium, and torch are optional dependencies")
class FiringBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.episode = SkeetEpisode(EpisodeConfig())
        self.episode.reset(21)

    def test_rule_waits_for_consecutive_on_target_steps(self) -> None:
        rule = RuleFiring(consecutive=2)
        self.episode.aim_error_rad = self.episode.aim_error_rad * 0.0
        self.assertEqual(rule.decide(self.episode), HOLD_ACTION)
        self.assertEqual(rule.decide(self.episode), FIRE_ACTION)
        rule.reset()
        self.assertEqual(rule.decide(self.episode), HOLD_ACTION)
        self.episode.aim_error_rad = self.episode.aim_error_rad + 0.1
        self.assertEqual(rule.decide(self.episode), HOLD_ACTION)
        with self.assertRaises(ValueError):
            RuleFiring(0)

    def test_rule_does_not_fire_on_stale_input(self) -> None:
        rule = RuleFiring(consecutive=1)
        self.episode.aim_error_rad = self.episode.aim_error_rad * 0.0
        self.episode.last_measurement_s = self.episode.time_s - 1.0
        self.assertEqual(rule.decide(self.episode), HOLD_ACTION)

    def test_engagement_outcomes_and_summary(self) -> None:
        never = run_engagement(self.episode, PidTracker(0.2), NeverFire(), 21)
        self.assertIn(never.outcome, {"landed", "lost", "horizon"})
        self.assertIsNone(never.fire_time_s)
        self.assertEqual(len(never.true_errors_deg), never.steps)  # one per decision
        immediate = run_engagement(self.episode, PidTracker(), AlwaysFire(), 21)
        self.assertIn(immediate.outcome, {"hit", "miss"})
        self.assertEqual(immediate.steps, 0)
        self.assertAlmostEqual(immediate.fire_time_s, 0.0)
        summary = summarize([never, immediate])
        self.assertEqual(summary["episodes"], 2)
        self.assertAlmostEqual(summary["no_shot_rate"], 0.5)
        self.assertAlmostEqual(summary["hit_rate"] + summary["miss_rate"], 0.5)
        self.assertEqual(sum(summary["outcomes"].values()), 2)


@unittest.skipUnless(TRAIN_AVAILABLE, "numpy, gymnasium, and torch are optional dependencies")
class TrainingSmokeTests(unittest.TestCase):
    def test_train_then_evaluate_writes_a_simulation_only_run(self) -> None:
        threads = torch.get_num_threads()
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = root / "small.toml"
                config.write_text(SMALL_CONFIG, encoding="utf-8")
                output = root / "run"
                with redirect_stdout(io.StringIO()) as printed:
                    code = main(["train", "--config", str(config), "--output", str(output)])
                self.assertEqual(code, 0)
                self.assertIn("SIMULATION ONLY", printed.getvalue())
                run = json.loads((output / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(run["status"], "completed")
                self.assertEqual(run["mode"], "SIMULATION")
                self.assertEqual(run["hardware_output"], "none")
                self.assertIn(run["pid_lead_s"], (0.0, 0.2))
                self.assertIn(run["rule_consecutive"], (1, 2))
                for name in ("tracker.pt", "firing.pt", "training_history.json"):
                    self.assertTrue((output / name).is_file(), name)
                report = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
                self.assertEqual(set(report["tracking"]), {"pid", "pid_lead", "ppo"})
                self.assertEqual(
                    set(report["engagement"]),
                    {"pid+rule", "pid_lead+rule", "ppo+rule", "ppo+ppo", "pid_lead+ppo"},
                )
                for row in report["engagement"].values():
                    self.assertEqual(row["episodes"], 3)
                with redirect_stdout(io.StringIO()) as printed:
                    code = main(["evaluate", "--run", str(output), "--episodes", "2"])
                self.assertEqual(code, 0)
                self.assertIn("pid_lead+rule", printed.getvalue())
        finally:
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
