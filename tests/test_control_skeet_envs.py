import ast
import importlib.util
import math
import os
import subprocess
import sys
import unittest
import warnings
from dataclasses import replace
from pathlib import Path

RL_ENV_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("numpy", "gymnasium")
)

if RL_ENV_AVAILABLE:
    import numpy as np
    from gymnasium.utils.env_checker import check_env

    from laser_turret.control.pid import ControlMode
    from laser_turret.control.skeet_envs import (
        FIRE_ACTION,
        FIRING_OBSERVATION_SIZE,
        HOLD_ACTION,
        TRACKER_OBSERVATION_SIZE,
        EpisodeConfig,
        FiringRewardValues,
        PidTracker,
        SkeetEpisode,
        SkeetFiringEnv,
        SkeetTrackerEnv,
        TrackerRewardWeights,
        firing_reward,
        tracker_reward,
    )
    from laser_turret.simulation.skeet import (
        BeamResult,
        SensorConfig,
        SkeetWorldConfig,
        bearing_of,
    )

SOURCE = Path(__file__).resolve().parents[1] / "src"
SKEET_MODULES = (
    SOURCE / "laser_turret" / "simulation" / "skeet.py",
    SOURCE / "laser_turret" / "control" / "skeet_envs.py",
    SOURCE / "laser_turret" / "control" / "ppo.py",
    SOURCE / "laser_turret" / "control" / "skeet_train.py",
)
FORBIDDEN_IMPORTS = (
    "serial",
    "usb",
    "laser_turret.integration",
    "laser_turret.detection.live_tracker",
    "laser_turret.detection.frame_source",
    "switch_controller",
    "pico",
)


def _true_bearing(episode: "SkeetEpisode") -> tuple[float, float]:
    assert episode.trajectory is not None
    return bearing_of(episode.trajectory.position(episode.time_s))


@unittest.skipUnless(RL_ENV_AVAILABLE, "numpy and gymnasium are optional dependencies")
class RewardTests(unittest.TestCase):
    def test_tracker_reward_matches_the_design_formula(self) -> None:
        weights = TrackerRewardWeights()
        error = np.array([1.0, 0.5])
        action = np.array([0.4, -0.2])
        previous = np.array([0.1, 0.1])
        expected = 1.0 - 0.5 * (1.0 + 0.25) - 0.01 * (0.16 + 0.04) - 0.05 * (0.09 + 0.09) - 0.0
        self.assertAlmostEqual(tracker_reward(error, action, previous, 0.9, weights), expected)
        far = tracker_reward(np.array([3.0, 0.0]), np.zeros(2), np.zeros(2), 0.4, weights)
        self.assertAlmostEqual(far, -0.5 * 9.0 - 2.0)

    def test_firing_reward_cases(self) -> None:
        values = FiringRewardValues()
        hit = BeamResult(True, 0.02, 0.0)
        miss = BeamResult(False, 0.4, 0.01)
        self.assertEqual(firing_reward(FIRE_ACTION, hit, 0.5, 3, values), 10.0)
        self.assertEqual(firing_reward(FIRE_ACTION, miss, 0.5, 3, values), -5.0)
        self.assertEqual(firing_reward(HOLD_ACTION, None, 2.5, 0, values), 0.01)
        self.assertEqual(firing_reward(HOLD_ACTION, None, 1.0, 11, values), -0.1)
        self.assertEqual(firing_reward(HOLD_ACTION, None, 1.0, 10, values), 0.0)
        with self.assertRaises(ValueError):
            firing_reward(FIRE_ACTION, None, 0.5, 3, values)


@unittest.skipUnless(RL_ENV_AVAILABLE, "numpy and gymnasium are optional dependencies")
class EpisodeSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.episode = SkeetEpisode(EpisodeConfig())
        self.episode.reset(11)

    def test_reset_is_deterministic_per_seed(self) -> None:
        other = SkeetEpisode(EpisodeConfig())
        other.reset(11)
        np.testing.assert_array_equal(
            self.episode.tracker_observation(), other.tracker_observation()
        )
        self.assertEqual(self.episode.steps, 0)
        self.assertEqual(self.episode.on_target_steps, 0)
        self.assertAlmostEqual(self.episode.elapsed_s, 0.0)

    def test_stale_measurement_forces_hold(self) -> None:
        self.episode.last_measurement_s = self.episode.time_s - 0.2
        self.assertTrue(self.episode.stale)
        command = self.episode.velocity_command(np.array([1.0, 1.0]))
        self.assertIs(command.mode, ControlMode.HOLD)
        self.assertEqual(command.pan_rad, self.episode.measured_pan_rad)
        self.assertEqual(command.tilt_rad, self.episode.measured_tilt_rad)

    def test_lost_track_forces_hold(self) -> None:
        self.episode.confidence = 0.1
        self.assertTrue(self.episode.lost)
        self.assertIs(self.episode.velocity_command(np.ones(2)).mode, ControlMode.HOLD)

    def test_velocity_command_is_clipped_and_limited(self) -> None:
        episode = self.episode
        saturated = episode.velocity_command(np.array([5.0, -5.0]))
        unit = episode.velocity_command(np.array([1.0, -1.0]))
        self.assertIs(unit.mode, ControlMode.ACTIVE)
        self.assertAlmostEqual(saturated.pan_rad, unit.pan_rad)
        self.assertAlmostEqual(saturated.tilt_rad, unit.tilt_rad)
        reach = episode.plant.max_rate_rad_s * episode.plant.tracking_time_s
        self.assertAlmostEqual(unit.pan_rad - episode.measured_pan_rad, reach)
        episode.measured_pan_rad = episode.plant.pan_max_rad - 0.01
        near_limit = episode.velocity_command(np.array([1.0, 0.0]))
        self.assertLessEqual(near_limit.pan_rad, episode.plant.pan_max_rad)

    def test_missing_detections_end_the_episode_as_lost(self) -> None:
        world = replace(SkeetWorldConfig(), sensor=SensorConfig(detection_probability=0.0))
        env = SkeetTrackerEnv(EpisodeConfig(world=world, acquisition_steps=0))
        env.reset(seed=3)
        terminated = False
        info: dict = {}
        for _ in range(10):
            _, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
            self.assertFalse(truncated)
            if terminated:
                break
        self.assertTrue(terminated)
        self.assertTrue(info["lost"])
        self.assertLess(reward, 0.0)

    def test_pid_lead_must_be_non_negative(self) -> None:
        with self.assertRaises(ValueError):
            PidTracker(-0.1)

    def test_lead_compensated_pid_tracks_tighter_than_plain_pid(self) -> None:
        def median_error(tracker: PidTracker) -> float:
            errors = []
            for seed in range(20):
                self.episode.reset(500 + seed)
                tracker.reset()
                while not self.episode.done:
                    errors.append(self.episode.true_aim_error_deg())
                    self.episode.step(tracker.command(self.episode))
            return float(np.median(errors))

        self.assertLess(median_error(PidTracker(0.2)), 0.8 * median_error(PidTracker()))


@unittest.skipUnless(RL_ENV_AVAILABLE, "numpy and gymnasium are optional dependencies")
class EnvironmentTests(unittest.TestCase):
    def test_tracker_env_passes_gymnasium_checker(self) -> None:
        env = SkeetTrackerEnv()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check_env(env, skip_render_check=True)
        self.assertEqual(env.observation_space.shape, (TRACKER_OBSERVATION_SIZE,))
        self.assertEqual(env.action_space.shape, (2,))

    def test_firing_env_passes_gymnasium_checker(self) -> None:
        env = SkeetFiringEnv(PidTracker(0.2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check_env(env, skip_render_check=True)
        self.assertEqual(env.observation_space.shape, (FIRING_OBSERVATION_SIZE,))
        self.assertEqual(env.action_space.n, 2)

    def test_tracker_episode_runs_to_a_terminal_state(self) -> None:
        env = SkeetTrackerEnv()
        observation, _ = env.reset(seed=8)
        self.assertTrue(env.observation_space.contains(observation))
        for _ in range(EpisodeConfig().max_steps):
            observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
            self.assertTrue(env.observation_space.contains(observation))
            self.assertTrue(math.isfinite(reward))
            if terminated or truncated:
                break
        self.assertTrue(info["lost"] or info["landed"] or truncated)

    def test_pulse_on_the_object_hits_and_ends_the_episode(self) -> None:
        env = SkeetFiringEnv(PidTracker())
        env.reset(seed=5)
        episode = env.episode
        episode.plant.pan_rad, episode.plant.tilt_rad = _true_bearing(episode)
        _, reward, terminated, truncated, info = env.step(FIRE_ACTION)
        self.assertEqual((reward, terminated, truncated), (10.0, True, False))
        self.assertEqual(info["outcome"], "hit")

    def test_fire_far_off_target_misses(self) -> None:
        env = SkeetFiringEnv(PidTracker())
        env.reset(seed=5)
        episode = env.episode
        pan, tilt = _true_bearing(episode)
        episode.plant.pan_rad, episode.plant.tilt_rad = pan + math.radians(10.0), tilt
        _, reward, terminated, _, info = env.step(FIRE_ACTION)
        self.assertEqual((reward, terminated, info["outcome"]), (-5.0, True, "miss"))

    def test_hold_rewards_patience_and_penalizes_hesitation(self) -> None:
        env = SkeetFiringEnv(PidTracker())
        env.reset(seed=6)
        env.episode.aim_error_rad = np.array([math.radians(5.0), 0.0])
        _, reward, *_ = env.step(HOLD_ACTION)
        self.assertEqual(reward, 0.01)
        env.episode.aim_error_rad = np.zeros(2)
        env.episode.on_target_steps = 11
        _, reward, *_ = env.step(HOLD_ACTION)
        self.assertEqual(reward, -0.1)
        with self.assertRaises(ValueError):
            env.step(2)

    def test_holding_until_the_clay_lands_reports_the_outcome(self) -> None:
        env = SkeetFiringEnv(PidTracker(0.2))
        env.reset(seed=9)
        while True:
            _, _, terminated, truncated, info = env.step(HOLD_ACTION)
            if terminated or truncated:
                break
        self.assertIn(info["outcome"], {"landed", "lost", "horizon"})


class IsolationTests(unittest.TestCase):
    def test_skeet_modules_do_not_import_hardware_paths(self) -> None:
        for path in SKEET_MODULES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                for name in names:
                    for forbidden in FORBIDDEN_IMPORTS:
                        self.assertNotIn(forbidden, name, f"{path.name} imports {name}")

    def test_control_package_import_stays_dependency_free(self) -> None:
        environment = dict(os.environ, PYTHONPATH=str(SOURCE), PYTHONDONTWRITEBYTECODE="1")
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, laser_turret.control; "
                    "print(sorted(m for m in ('torch', 'gymnasium') if m in sys.modules))"
                ),
            ],
            capture_output=True,
            text=True,
            env=environment,
            check=True,
        )
        self.assertEqual(completed.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
