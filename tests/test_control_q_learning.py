import math
import unittest

from laser_turret.control.pid import ControlMode, DesiredBearing
from laser_turret.control.q_learning import (
    LOST_PENALTY,
    TabularQAgent,
    compare_with_pid,
    error_bin,
    make_bearings,
    pointing_reward,
    run_episode,
    train_agent,
)
from laser_turret.simulation.plant import (
    PROVISIONAL_PAN_MAX_RAD,
    PROVISIONAL_PAN_MIN_RAD,
    PROVISIONAL_TILT_MAX_RAD,
    PROVISIONAL_TILT_MIN_RAD,
    TwoAxisPlant,
)


class TabularQAgentTests(unittest.TestCase):
    def test_bin_edges_are_clamped_around_zero(self) -> None:
        width = 0.125

        self.assertEqual(error_bin(0.0, width), 4)
        self.assertEqual(error_bin(0.0625, width), 5)
        self.assertEqual(error_bin(-0.0625, width), 4)
        self.assertEqual(error_bin(-0.0625 - 1e-12, width), 3)
        self.assertEqual(error_bin(10.0, width), 8)
        self.assertEqual(error_bin(-10.0, width), 0)
        self.assertEqual(error_bin(0.0, width), error_bin(0.0, width))

    def test_default_limits_match_the_provisional_plant(self) -> None:
        agent = TabularQAgent()

        self.assertEqual(agent.pan_min_rad, PROVISIONAL_PAN_MIN_RAD)
        self.assertEqual(agent.pan_max_rad, PROVISIONAL_PAN_MAX_RAD)
        self.assertEqual(agent.tilt_min_rad, PROVISIONAL_TILT_MIN_RAD)
        self.assertEqual(agent.tilt_max_rad, PROVISIONAL_TILT_MAX_RAD)
        self.assertEqual(agent.mode, ControlMode.DISABLED)
        self.assertEqual(len(agent.q_table), 81)
        self.assertEqual(len(agent.q_table[0]), 25)
        self.assertEqual(agent.action_offsets(agent.zero_action), (0.0, 0.0))

    def test_pointing_reward_penalizes_growth_motion_limits_and_loss(self) -> None:
        improved = pointing_reward(
            pan_error_rad=0.1,
            tilt_error_rad=0.0,
            pan_error_before_rad=0.4,
            tilt_error_before_rad=0.0,
            pan_step_rad=0.0,
            tilt_step_rad=0.0,
            pan_at_limit=False,
            tilt_at_limit=False,
            lost=False,
        )
        stepped = pointing_reward(
            pan_error_rad=0.1,
            tilt_error_rad=0.0,
            pan_error_before_rad=0.4,
            tilt_error_before_rad=0.0,
            pan_step_rad=0.08,
            tilt_step_rad=0.0,
            pan_at_limit=False,
            tilt_at_limit=False,
            lost=False,
        )
        at_limit = pointing_reward(
            pan_error_rad=0.1,
            tilt_error_rad=0.0,
            pan_error_before_rad=0.4,
            tilt_error_before_rad=0.0,
            pan_step_rad=0.08,
            tilt_step_rad=0.0,
            pan_at_limit=True,
            tilt_at_limit=False,
            lost=False,
        )
        grew = pointing_reward(
            pan_error_rad=0.4,
            tilt_error_rad=0.0,
            pan_error_before_rad=0.1,
            tilt_error_before_rad=0.0,
            pan_step_rad=0.0,
            tilt_step_rad=0.0,
            pan_at_limit=False,
            tilt_at_limit=False,
            lost=False,
        )

        self.assertAlmostEqual(improved, 0.3)
        self.assertAlmostEqual(stepped, 0.3 - 0.25 * 0.08)
        self.assertLess(stepped, improved)
        self.assertLess(at_limit, stepped)
        self.assertLess(grew, 0.0)
        self.assertAlmostEqual(
            pointing_reward(
                pan_error_rad=0.0,
                tilt_error_rad=0.0,
                pan_error_before_rad=0.0,
                tilt_error_before_rad=0.0,
                pan_step_rad=0.0,
                tilt_step_rad=0.0,
                pan_at_limit=False,
                tilt_at_limit=False,
                lost=True,
            ),
            -LOST_PENALTY,
        )

    def test_invalid_bearings_hold_without_writing_the_table(self) -> None:
        agent = TabularQAgent()
        agent.set_mode(ControlMode.ACTIVE)
        agent.q_table[0][0] = 1.25
        before = _snapshot(agent)
        invalid = DesiredBearing(timestamp_s=0.0, pan_rad=0.4, tilt_rad=-0.2, valid=False)
        not_finite = DesiredBearing(timestamp_s=0.0, pan_rad=math.nan, tilt_rad=0.0, valid=True)
        stale = DesiredBearing(timestamp_s=0.0, pan_rad=0.4, tilt_rad=-0.2, valid=True)

        invalid_command = agent.command(invalid, 0.1, -0.05, 0.0)
        missing_command = agent.command(None, 0.1, -0.05, 0.01)
        agent.set_mode(ControlMode.ACTIVE)
        nan_command = agent.command(not_finite, 0.1, -0.05, 0.02)
        stale_command = agent.command(stale, 0.0, 0.0, agent.stale_after_s + 0.01)

        self.assertEqual(invalid_command.mode, ControlMode.HOLD)
        self.assertEqual(missing_command.mode, ControlMode.HOLD)
        self.assertEqual(nan_command.mode, ControlMode.HOLD)
        self.assertEqual(stale_command.mode, ControlMode.HOLD)
        self.assertAlmostEqual(invalid_command.pan_rad, 0.1)
        self.assertAlmostEqual(nan_command.tilt_rad, -0.05)
        self.assertEqual(_snapshot(agent), before)

    def test_disabled_output_does_not_move_the_plant_or_the_table(self) -> None:
        agent = TabularQAgent()
        before = _snapshot(agent)
        plant = TwoAxisPlant()
        bearing = DesiredBearing(timestamp_s=0.0, pan_rad=0.3, tilt_rad=0.1, valid=True)

        command = agent.command(bearing, plant.pan_rad, plant.tilt_rad, 0.0)
        state = plant.step(command, 0.05)

        self.assertEqual(command.mode, ControlMode.DISABLED)
        self.assertEqual(state.pan_rad, 0.0)
        self.assertEqual(state.tilt_rad, 0.0)
        self.assertEqual(state.applied_mode, ControlMode.DISABLED)
        self.assertEqual(_snapshot(agent), before)

    def test_actions_at_the_stops_stay_inside_the_soft_limits(self) -> None:
        agent = TabularQAgent()
        agent.set_mode(ControlMode.ACTIVE)
        legal = agent.legal_actions(agent.pan_max_rad, agent.tilt_min_rad)

        self.assertIn(agent.zero_action, legal)
        for action in range(agent.n_actions):
            command = agent.command_for_action(
                action,
                agent.pan_max_rad,
                agent.tilt_min_rad,
                0.0,
            )
            self.assertGreaterEqual(command.pan_rad, agent.pan_min_rad)
            self.assertLessEqual(command.pan_rad, agent.pan_max_rad)
            self.assertGreaterEqual(command.tilt_rad, agent.tilt_min_rad)
            self.assertLessEqual(command.tilt_rad, agent.tilt_max_rad)
        for action in legal:
            pan_offset, tilt_offset = agent.action_offsets(action)
            self.assertLessEqual(agent.pan_max_rad + pan_offset, agent.pan_max_rad)
            self.assertGreaterEqual(agent.tilt_min_rad + tilt_offset, agent.tilt_min_rad)

    def test_q_learning_update_matches_the_legal_max(self) -> None:
        agent = TabularQAgent(alpha=0.5, gamma=0.8)
        state = 3
        action = 1
        next_state = 4
        agent.q_table[state][action] = -0.4
        for next_action in range(agent.n_actions):
            agent.q_table[next_state][next_action] = -1.0
            agent.visits[next_state][next_action] = 1
        agent.q_table[next_state][3] = -0.25
        agent.q_table[next_state][24] = 100.0
        agent.visits[next_state][24] = 0

        updated = agent.update(state, action, -0.5, next_state, 0.0, 0.0)

        self.assertAlmostEqual(updated, -0.55)
        self.assertEqual(agent.visits[state][action], 1)

    def test_max_backup_ignores_actions_past_the_limit(self) -> None:
        agent = TabularQAgent(alpha=1.0, gamma=0.5)
        state = 1
        next_state = 2
        agent.q_table[state][0] = 0.0
        for action in agent.legal_actions(agent.pan_max_rad, 0.0):
            agent.q_table[next_state][action] = -1.0
            agent.visits[next_state][action] = 1
        agent.q_table[next_state][agent.zero_action] = -0.2
        legal = set(agent.legal_actions(agent.pan_max_rad, 0.0))
        illegal = next(action for action in range(agent.n_actions) if action not in legal)
        agent.q_table[next_state][illegal] = 50.0
        agent.visits[next_state][illegal] = 4

        updated = agent.update(
            state,
            0,
            -0.5,
            next_state,
            agent.pan_max_rad,
            0.0,
        )

        self.assertAlmostEqual(updated, -0.5 + 0.5 * -0.2)

    def test_sarsa_update_uses_the_behavior_action(self) -> None:
        agent = TabularQAgent(alpha=0.5, gamma=0.8)
        state = 3
        action = 1
        next_state = 4
        next_action = 0
        agent.q_table[state][action] = -0.4
        for candidate in range(agent.n_actions):
            agent.q_table[next_state][candidate] = -0.25
            agent.visits[next_state][candidate] = 1
        agent.q_table[next_state][next_action] = -0.9

        updated = agent.update(
            state,
            action,
            -0.5,
            next_state,
            0.0,
            0.0,
            next_action=next_action,
        )

        self.assertAlmostEqual(updated, -0.81)

    def test_lost_bearing_is_terminal_and_does_not_bootstrap(self) -> None:
        agent = TabularQAgent(alpha=1.0, gamma=0.9, seed=530)
        bearings = [
            DesiredBearing(timestamp_s=0.0, pan_rad=0.2, tilt_rad=0.0, valid=True),
            DesiredBearing(timestamp_s=0.05, pan_rad=0.2, tilt_rad=0.0, valid=False),
        ]
        run_episode(agent, bearings, dt=0.05, epsilon=0.0, train=True)

        state = agent.state_index(bearings[0], 0.0, 0.0)
        self.assertAlmostEqual(agent.q_table[state][agent.zero_action], -LOST_PENALTY)
        self.assertEqual(agent.visits[state][agent.zero_action], 1)
        written = [
            (row, column)
            for row, visits in enumerate(agent.visits)
            for column, count in enumerate(visits)
            if count
        ]
        self.assertEqual(written, [(state, agent.zero_action)])

    def test_training_lowers_greedy_error_without_leaving_the_limits(self) -> None:
        bearings = make_bearings(80, 0.05, 0.25, 0.05)
        agent = TabularQAgent(seed=530)
        before = run_episode(agent, bearings, dt=0.05, seed=530, epsilon=0.0, train=False)
        train_agent(agent, bearings, episodes=40, dt=0.05, seed=530)
        after = run_episode(agent, bearings, dt=0.05, seed=530, epsilon=0.0, train=False)

        self.assertLess(after.mean_abs_error_rad, before.mean_abs_error_rad)
        self.assertLess(after.final_abs_error_rad, before.final_abs_error_rad)
        self.assertEqual(before.limit_violations, 0)
        self.assertEqual(after.limit_violations, 0)
        self.assertEqual(after.hold_steps, 0)

    def test_pid_comparison_stays_finite_and_inside_the_limits(self) -> None:
        stationary = make_bearings(40, 0.05, 0.25, 0.05)
        moving = make_bearings(40, 0.05, -0.2, 0.0, pan_rate_rad_s=0.1)

        for bearings in (stationary, moving):
            pid_metrics, q_metrics = compare_with_pid(bearings, seed=530, train_episodes=20)
            self.assertEqual(pid_metrics.name, "pid")
            self.assertEqual(q_metrics.name, "q_learning")
            for metrics in (pid_metrics, q_metrics):
                self.assertTrue(math.isfinite(metrics.mean_abs_error_rad))
                self.assertTrue(math.isfinite(metrics.final_abs_error_rad))
                self.assertEqual(metrics.limit_violations, 0)
                self.assertGreaterEqual(metrics.hold_steps, 0)


def _snapshot(agent: TabularQAgent) -> tuple[list[list[float]], list[list[int]]]:
    return (
        [row[:] for row in agent.q_table],
        [row[:] for row in agent.visits],
    )


if __name__ == "__main__":
    unittest.main()
