import importlib.util
import tempfile
import unittest
from pathlib import Path

PPO_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("numpy", "gymnasium", "torch")
)

if PPO_AVAILABLE:
    import gymnasium as gym
    import numpy as np
    import torch

    from laser_turret.control.ppo import (
        ActorCritic,
        PPOConfig,
        RunningMeanStd,
        compute_gae,
        config_dict,
        load_policy,
        save_policy,
        train_ppo,
    )

    class OneStepBandit(gym.Env):
        """Discrete(2): action 1 pays +1, action 0 pays 0; every episode is one step."""

        observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(1, dtype=np.float32), float(action), True, False, {}

    class OneStepTarget(gym.Env):
        """Box(1): reward -(a - 0.5)^2; every episode is one step."""

        observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            value = float(np.clip(action, -1.0, 1.0)[0])
            return np.zeros(1, dtype=np.float32), -((value - 0.5) ** 2), True, False, {}


@unittest.skipUnless(PPO_AVAILABLE, "numpy, gymnasium, and torch are optional dependencies")
class GaeTests(unittest.TestCase):
    def test_gae_handles_termination_truncation_and_continuation(self) -> None:
        rewards = np.array([1.0, 2.0, 3.0])
        values = np.array([0.5, 0.25, 1.0])
        # step 0 continues into step 1; step 1 is truncated (bootstrap 4.0);
        # step 2 terminates (no bootstrap).
        next_values = np.array([0.25, 4.0, 0.0])
        ends = np.array([False, True, True])
        gamma, lam = 0.9, 0.8
        advantages, returns = compute_gae(rewards, values, next_values, ends, gamma, lam)
        delta2 = 3.0 - 1.0
        delta1 = 2.0 + 0.9 * 4.0 - 0.25
        delta0 = 1.0 + 0.9 * 0.25 - 0.5
        expected = np.array([delta0 + gamma * lam * delta1, delta1, delta2])
        np.testing.assert_allclose(advantages, expected)
        np.testing.assert_allclose(returns, expected + values)

    def test_running_variance_matches_numpy(self) -> None:
        data = np.random.default_rng(0).normal(3.0, 2.0, size=1000)
        stats = RunningMeanStd()
        for chunk in np.array_split(data, 7):
            stats.update(chunk)
        stats.update(np.array([]))
        self.assertAlmostEqual(stats.mean, float(data.mean()), places=3)
        self.assertAlmostEqual(stats.var, float(data.var()), places=2)


@unittest.skipUnless(PPO_AVAILABLE, "numpy, gymnasium, and torch are optional dependencies")
class ActorCriticTests(unittest.TestCase):
    def test_constructor_requires_exactly_one_action_kind(self) -> None:
        with self.assertRaises(ValueError):
            ActorCritic(3)
        with self.assertRaises(ValueError):
            ActorCritic(3, action_size=2, action_count=2)

    def test_actions_have_the_right_type_and_shape(self) -> None:
        torch.manual_seed(0)
        continuous = ActorCritic(4, action_size=2)
        action = continuous.act(np.zeros(4))
        self.assertEqual(action.shape, (2,))
        np.testing.assert_array_equal(action, continuous.act(np.zeros(4)))
        discrete = ActorCritic(4, action_count=3)
        self.assertIn(discrete.act(np.zeros(4)), (0, 1, 2))
        self.assertIsInstance(discrete.act(np.zeros(4), deterministic=False), int)

    def test_save_and_load_round_trip(self) -> None:
        torch.manual_seed(1)
        model = ActorCritic(5, action_size=2, hidden_sizes=(16, 8))
        observation = np.linspace(-1.0, 1.0, 5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "policy.pt"
            save_policy(path, model, {"agent": "test"})
            loaded, metadata = load_policy(path)
        self.assertEqual(metadata, {"agent": "test"})
        self.assertEqual(loaded.hidden_sizes, (16, 8))
        np.testing.assert_allclose(loaded.act(observation), model.act(observation))

    def test_config_validation_and_serialization(self) -> None:
        with self.assertRaises(ValueError):
            PPOConfig(minibatch_size=0)
        with self.assertRaises(ValueError):
            PPOConfig(rollout_steps=64, minibatch_size=128)
        with self.assertRaises(ValueError):
            PPOConfig(gamma=0.0)
        with self.assertRaises(ValueError):
            PPOConfig(clip_range=0.0)
        self.assertEqual(config_dict(PPOConfig())["hidden_sizes"], [64, 64])


@unittest.skipUnless(PPO_AVAILABLE, "numpy, gymnasium, and torch are optional dependencies")
class TrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self) -> None:
        torch.set_num_threads(self.threads)

    def test_discrete_policy_learns_the_paying_action(self) -> None:
        config = PPOConfig(total_steps=2048, rollout_steps=256, minibatch_size=64, epochs=4, seed=3)
        model, history = train_ppo(OneStepBandit(), config)
        self.assertEqual(model.act(np.zeros(1)), 1)
        self.assertEqual(len(history), 8)
        self.assertGreater(history[-1]["mean_return"], history[0]["mean_return"])

    def test_continuous_policy_moves_toward_the_best_action(self) -> None:
        config = PPOConfig(
            total_steps=6144,
            rollout_steps=512,
            minibatch_size=64,
            epochs=10,
            learning_rate=1e-3,
            seed=4,
        )
        model, _ = train_ppo(OneStepTarget(), config)
        self.assertAlmostEqual(float(model.act(np.zeros(1))[0]), 0.5, delta=0.15)

    def test_unsupported_action_space_is_rejected(self) -> None:
        class MultiBinaryEnv(OneStepBandit):
            action_space = gym.spaces.MultiBinary(2)

        with self.assertRaises(TypeError):
            train_ppo(MultiBinaryEnv(), PPOConfig(total_steps=8, rollout_steps=8, minibatch_size=8))


if __name__ == "__main__":
    unittest.main()
