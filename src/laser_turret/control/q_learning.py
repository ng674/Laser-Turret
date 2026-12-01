"""Tabular Q-learning for a discretized pan/tilt pointing task.

Simulation only. The table sees quantized pointing error and emits the same
``JointCommand`` as ``BoundedPID``. Joint rate is hidden, so this is a coarse
educational model rather than a continuous servo replacement.

Bin widths, step sizes, reward weights, and joint limits are provisional.
They are unmeasured stand-ins, matching the fake plant.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from ..simulation.plant import (
    PROVISIONAL_PAN_MAX_RAD,
    PROVISIONAL_PAN_MIN_RAD,
    PROVISIONAL_TILT_MAX_RAD,
    PROVISIONAL_TILT_MIN_RAD,
    TwoAxisPlant,
)
from .pid import BoundedPID, ControlMode, DesiredBearing, JointCommand

# Provisional discretization. Not a measured property of the turret.
N_BINS = 9
STEPS_PER_AXIS = 5
PAN_BIN_WIDTH_RAD = 0.08
TILT_BIN_WIDTH_RAD = 0.08
PAN_STEP_RAD = 0.08
TILT_STEP_RAD = 0.08
ERROR_WEIGHT = 1.0
STEP_WEIGHT = 0.25
LIMIT_WEIGHT = 0.5
LOST_PENALTY = 5.0
DEFAULT_ALPHA = 0.4
DEFAULT_GAMMA = 0.9
DEFAULT_DT_S = 0.05
DEFAULT_TRAIN_EPISODES = 40

_CENTER_STEP = STEPS_PER_AXIS // 2
_N_ACTIONS = STEPS_PER_AXIS * STEPS_PER_AXIS
_ZERO_ACTION = _CENTER_STEP * STEPS_PER_AXIS + _CENTER_STEP


def error_bin(error: float, width: float, n_bins: int = N_BINS) -> int:
    """Quantize a signed error into a clamped bin centered on zero.

    Bin ``n_bins // 2`` covers ``[-width / 2, width / 2)``. Errors outside the
    outer edges stay in the end bins.
    """

    if n_bins < 1 or n_bins % 2 == 0:
        raise ValueError("n_bins must be a positive odd number")
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("width must be positive and finite")
    if not math.isfinite(error):
        raise ValueError("error must be finite")
    center = n_bins // 2
    raw = math.floor(error / width + center + 0.5)
    if raw < 0:
        return 0
    if raw >= n_bins:
        return n_bins - 1
    return int(raw)


def pointing_reward(
    *,
    pan_error_rad: float,
    tilt_error_rad: float,
    pan_error_before_rad: float,
    tilt_error_before_rad: float,
    pan_step_rad: float,
    tilt_step_rad: float,
    pan_at_limit: bool,
    tilt_at_limit: bool,
    lost: bool,
    error_weight: float = ERROR_WEIGHT,
    step_weight: float = STEP_WEIGHT,
    limit_weight: float = LIMIT_WEIGHT,
    lost_penalty: float = LOST_PENALTY,
) -> float:
    """Cost of the change in absolute pointing error, motion, and limits.

    Absolute error inside one bin is almost the same for every action, so the
    penalty is the increase in ``|pan| + |tilt|`` error across the step. A step
    that cuts that error is rewarded. Nonzero commands and joints already on a
    limit add smaller penalties. A missing next bearing replaces the tracking
    cost with ``lost_penalty``. Weights are provisional.
    """

    if lost:
        return -lost_penalty
    after = abs(pan_error_rad) + abs(tilt_error_rad)
    before = abs(pan_error_before_rad) + abs(tilt_error_before_rad)
    error_cost = error_weight * (after - before)
    step_cost = step_weight * (abs(pan_step_rad) + abs(tilt_step_rad))
    limit_cost = limit_weight * (float(pan_at_limit) + float(tilt_at_limit))
    return -(error_cost + step_cost + limit_cost)


def make_bearings(
    horizon: int,
    dt: float,
    pan_rad: float,
    tilt_rad: float,
    *,
    pan_rate_rad_s: float = 0.0,
    tilt_rate_rad_s: float = 0.0,
) -> list[DesiredBearing]:
    """Build a fresh bearing at every control step, optionally sweeping."""

    if horizon < 1:
        raise ValueError("horizon must be positive")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be positive and finite")
    bearings: list[DesiredBearing] = []
    for step in range(horizon):
        now = step * dt
        bearings.append(
            DesiredBearing(
                timestamp_s=now,
                pan_rad=pan_rad + pan_rate_rad_s * now,
                tilt_rad=tilt_rad + tilt_rate_rad_s * now,
                valid=True,
            )
        )
    return bearings


@dataclass(frozen=True, slots=True)
class ControllerMetrics:
    """One rollout of a simulation controller. Errors are radians."""

    name: str
    mean_abs_error_rad: float
    final_abs_error_rad: float
    hold_steps: int
    limit_violations: int


class TabularQAgent:
    """Q-learning over quantized pan/tilt error.

    The table starts at zero. Greedy selection and the max backup use actions
    that have already been updated, and an untried action stays at that prior.
    When a state has never been tried, greedy holds with the zero step. Actions
    that would command past a soft limit are masked out of both.
    """

    def __init__(
        self,
        *,
        alpha: float = DEFAULT_ALPHA,
        gamma: float = DEFAULT_GAMMA,
        n_bins: int = N_BINS,
        pan_bin_width_rad: float = PAN_BIN_WIDTH_RAD,
        tilt_bin_width_rad: float = TILT_BIN_WIDTH_RAD,
        pan_step_rad: float = PAN_STEP_RAD,
        tilt_step_rad: float = TILT_STEP_RAD,
        pan_min_rad: float = PROVISIONAL_PAN_MIN_RAD,
        pan_max_rad: float = PROVISIONAL_PAN_MAX_RAD,
        tilt_min_rad: float = PROVISIONAL_TILT_MIN_RAD,
        tilt_max_rad: float = PROVISIONAL_TILT_MAX_RAD,
        stale_after_s: float = 0.150,
        command_lifetime_s: float = 0.050,
        seed: int = 530,
    ) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma must be in [0, 1)")
        if n_bins < 1 or n_bins % 2 == 0:
            raise ValueError("n_bins must be a positive odd number")
        if pan_min_rad >= pan_max_rad or tilt_min_rad >= tilt_max_rad:
            raise ValueError("joint limits must be ordered")
        if pan_step_rad <= 0.0 or tilt_step_rad <= 0.0:
            raise ValueError("action steps must be positive")
        if pan_bin_width_rad <= 0.0 or tilt_bin_width_rad <= 0.0:
            raise ValueError("bin widths must be positive")
        if command_lifetime_s <= 0.0 or stale_after_s < 0.0:
            raise ValueError("command lifetime must be positive and stale_after_s non-negative")
        self.alpha = alpha
        self.gamma = gamma
        self.n_bins = n_bins
        self.pan_bin_width_rad = pan_bin_width_rad
        self.tilt_bin_width_rad = tilt_bin_width_rad
        self.pan_step_rad = pan_step_rad
        self.tilt_step_rad = tilt_step_rad
        self.pan_min_rad = pan_min_rad
        self.pan_max_rad = pan_max_rad
        self.tilt_min_rad = tilt_min_rad
        self.tilt_max_rad = tilt_max_rad
        self.stale_after_s = stale_after_s
        self.command_lifetime_s = command_lifetime_s
        self.seed = seed
        self.mode = ControlMode.DISABLED
        self.n_actions = _N_ACTIONS
        self.zero_action = _ZERO_ACTION
        n_states = n_bins * n_bins
        self.q_table = [[0.0 for _ in range(self.n_actions)] for _ in range(n_states)]
        self.visits = [[0 for _ in range(self.n_actions)] for _ in range(n_states)]
        self.last_action: int | None = None
        self._rng = random.Random(seed)
        self._sequence = 0

    def set_mode(self, mode: ControlMode) -> None:
        if not isinstance(mode, ControlMode):
            raise TypeError("mode must be a ControlMode")
        self.mode = mode
        if mode is not ControlMode.ACTIVE:
            self.last_action = None

    def state_index(
        self,
        bearing: DesiredBearing,
        measured_pan_rad: float,
        measured_tilt_rad: float,
    ) -> int:
        """Bin pointing error. Rate is intentionally absent."""

        pan_bin = error_bin(
            bearing.pan_rad - measured_pan_rad,
            self.pan_bin_width_rad,
            self.n_bins,
        )
        tilt_bin = error_bin(
            bearing.tilt_rad - measured_tilt_rad,
            self.tilt_bin_width_rad,
            self.n_bins,
        )
        return pan_bin * self.n_bins + tilt_bin

    def action_offsets(self, action: int) -> tuple[float, float]:
        """Pan and tilt position steps for one discrete action."""

        self._check_action(action)
        pan_i, tilt_i = divmod(action, STEPS_PER_AXIS)
        pan_offset = (pan_i - _CENTER_STEP) * self.pan_step_rad
        tilt_offset = (tilt_i - _CENTER_STEP) * self.tilt_step_rad
        return pan_offset, tilt_offset

    def legal_actions(self, measured_pan_rad: float, measured_tilt_rad: float) -> list[int]:
        """Actions whose unclamped command stays inside the soft limits."""

        legal: list[int] = []
        for action in range(self.n_actions):
            pan_offset, tilt_offset = self.action_offsets(action)
            pan_command = measured_pan_rad + pan_offset
            tilt_command = measured_tilt_rad + tilt_offset
            pan_ok = self.pan_min_rad <= pan_command <= self.pan_max_rad
            tilt_ok = self.tilt_min_rad <= tilt_command <= self.tilt_max_rad
            if pan_ok and tilt_ok:
                legal.append(action)
        if not legal:
            return [self.zero_action]
        return legal

    def select_action(
        self,
        state: int,
        measured_pan_rad: float,
        measured_tilt_rad: float,
        epsilon: float,
    ) -> int:
        """Epsilon-greedy over legal actions. Greedy ignores untried actions."""

        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self._check_state(state)
        legal = self.legal_actions(measured_pan_rad, measured_tilt_rad)
        if epsilon > 0.0 and self._rng.random() < epsilon:
            return self._rng.choice(legal)
        visited = [action for action in legal if self.visits[state][action] > 0]
        if not visited:
            if self.zero_action in legal:
                return self.zero_action
            return legal[0]
        return max(visited, key=lambda action: (self.q_table[state][action], -action))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        next_measured_pan_rad: float,
        next_measured_tilt_rad: float,
        *,
        next_action: int | None = None,
        terminal: bool = False,
    ) -> float:
        """Apply one Q-learning update, or SARSA when ``next_action`` is set.

        ``next_action`` is the action the behavior policy will take in
        ``next_state``. Omit it to back up ``max`` over legal actions.
        A terminal step, including a lost bearing, does not bootstrap.
        """

        self._check_state(state)
        self._check_state(next_state)
        self._check_action(action)
        if next_action is None or terminal:
            if terminal:
                target = reward
            else:
                target = reward + self.gamma * self._max_legal_q(
                    next_state,
                    next_measured_pan_rad,
                    next_measured_tilt_rad,
                )
        else:
            self._check_action(next_action)
            target = reward + self.gamma * self.q_table[next_state][next_action]
        current = self.q_table[state][action]
        updated = current + self.alpha * (target - current)
        self.q_table[state][action] = updated
        self.visits[state][action] += 1
        return updated

    def command(
        self,
        bearing: DesiredBearing | None,
        measured_pan_rad: float,
        measured_tilt_rad: float,
        now_s: float,
        *,
        epsilon: float = 0.0,
    ) -> JointCommand:
        """Return the next command. Invalid or stale bearings become HOLD.

        HOLD and DISABLED do not read or write the Q-table.
        """

        if not math.isfinite(now_s):
            raise ValueError("now_s must be finite")
        if not math.isfinite(measured_pan_rad) or not math.isfinite(measured_tilt_rad):
            raise ValueError("measured joints must be finite")
        mode = self._resolve_mode(bearing, now_s)
        if mode is not ControlMode.ACTIVE or bearing is None:
            self.last_action = None
            return self._command(mode, now_s, measured_pan_rad, measured_tilt_rad)
        state = self.state_index(bearing, measured_pan_rad, measured_tilt_rad)
        action = self.select_action(state, measured_pan_rad, measured_tilt_rad, epsilon)
        self.last_action = action
        return self.command_for_action(action, measured_pan_rad, measured_tilt_rad, now_s)

    def command_for_action(
        self,
        action: int,
        measured_pan_rad: float,
        measured_tilt_rad: float,
        now_s: float,
    ) -> JointCommand:
        """Turn one discrete action into a clamped position command."""

        pan_offset, tilt_offset = self.action_offsets(action)
        return self._command(
            ControlMode.ACTIVE,
            now_s,
            measured_pan_rad + pan_offset,
            measured_tilt_rad + tilt_offset,
        )

    def _max_legal_q(
        self,
        state: int,
        measured_pan_rad: float,
        measured_tilt_rad: float,
    ) -> float:
        """Best backed-up value among legal actions that have been updated.

        Untried entries remain zero. Leaving them in the max would hide every
        learned penalty, because rewards in this task are negative.
        """

        legal = self.legal_actions(measured_pan_rad, measured_tilt_rad)
        tried = [action for action in legal if self.visits[state][action] > 0]
        if not tried:
            return 0.0
        return max(self.q_table[state][action] for action in tried)

    def _resolve_mode(self, bearing: DesiredBearing | None, now_s: float) -> ControlMode:
        if self.mode is ControlMode.DISABLED:
            return ControlMode.DISABLED
        if self.mode is ControlMode.HOLD or not self._bearing_is_fresh(bearing, now_s):
            return ControlMode.HOLD
        return ControlMode.ACTIVE

    def _bearing_is_fresh(self, bearing: DesiredBearing | None, now_s: float) -> bool:
        return _bearing_is_fresh(bearing, now_s, self.stale_after_s)

    def _command(
        self,
        mode: ControlMode,
        now_s: float,
        pan_rad: float,
        tilt_rad: float,
    ) -> JointCommand:
        self._sequence += 1
        return JointCommand(
            sequence=self._sequence,
            timestamp_s=now_s,
            expiry_s=now_s + self.command_lifetime_s,
            mode=mode,
            pan_rad=_clamp(pan_rad, self.pan_min_rad, self.pan_max_rad),
            tilt_rad=_clamp(tilt_rad, self.tilt_min_rad, self.tilt_max_rad),
        )

    def _check_state(self, state: int) -> None:
        if not 0 <= state < len(self.q_table):
            raise ValueError("state is outside the table")

    def _check_action(self, action: int) -> None:
        if not 0 <= action < self.n_actions:
            raise ValueError("action is outside the table")


def run_episode(
    agent: TabularQAgent,
    bearings: list[DesiredBearing],
    *,
    dt: float = DEFAULT_DT_S,
    seed: int = 530,
    epsilon: float = 0.0,
    train: bool = False,
    algorithm: str = "q_learning",
    initial_pan_rad: float = 0.0,
    initial_tilt_rad: float = 0.0,
) -> ControllerMetrics:
    """Roll the agent out on a fresh fake plant.

    ``train`` writes the Q-table. ``algorithm`` is ``q_learning`` or ``sarsa``.
    Evaluation should call this with ``epsilon=0`` and ``train=False``.
    """

    if algorithm not in {"q_learning", "sarsa"}:
        raise ValueError("algorithm must be 'q_learning' or 'sarsa'")
    if not bearings:
        raise ValueError("bearings must not be empty")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be positive and finite")
    agent.set_mode(ControlMode.ACTIVE)
    plant = TwoAxisPlant(
        seed=seed,
        observation_stddev_rad=0.0,
        initial_pan_rad=initial_pan_rad,
        initial_tilt_rad=initial_tilt_rad,
    )
    errors: list[float] = []
    hold_steps = 0
    limit_violations = 0
    pending_action: int | None = None

    for index, bearing in enumerate(bearings):
        now = bearing.timestamp_s
        measured_pan, measured_tilt = plant.measure()
        fresh = _bearing_is_fresh(bearing, now, agent.stale_after_s)
        if not fresh:
            command = agent.command(bearing, measured_pan, measured_tilt, now)
            hold_steps += int(command.mode is ControlMode.HOLD)
            limit_violations += _command_violations(agent, command)
            plant.step(command, dt)
            pending_action = None
            continue

        state = agent.state_index(bearing, measured_pan, measured_tilt)
        if pending_action is None:
            action = agent.select_action(state, measured_pan, measured_tilt, epsilon)
        else:
            action = pending_action
            pending_action = None
        agent.last_action = action
        offsets = agent.action_offsets(action)
        command = agent.command_for_action(action, measured_pan, measured_tilt, now)
        limit_violations += _command_violations(agent, command)
        plant_state = plant.step(command, dt)
        limit_violations += _state_violations(plant, plant_state.pan_rad, plant_state.tilt_rad)
        next_pan, next_tilt = plant.pan_rad, plant.tilt_rad
        pan_error = bearing.pan_rad - next_pan
        tilt_error = bearing.tilt_rad - next_tilt
        errors.append(abs(pan_error) + abs(tilt_error))

        next_bearing = bearings[index + 1] if index + 1 < len(bearings) else None
        lost = next_bearing is not None and not _bearing_is_fresh(
            next_bearing,
            next_bearing.timestamp_s,
            agent.stale_after_s,
        )
        if not train:
            continue
        reward = pointing_reward(
            pan_error_rad=pan_error,
            tilt_error_rad=tilt_error,
            pan_error_before_rad=bearing.pan_rad - measured_pan,
            tilt_error_before_rad=bearing.tilt_rad - measured_tilt,
            pan_step_rad=offsets[0],
            tilt_step_rad=offsets[1],
            pan_at_limit=plant_state.pan_at_limit,
            tilt_at_limit=plant_state.tilt_at_limit,
            lost=lost,
        )
        if next_bearing is None or lost:
            agent.update(
                state,
                action,
                reward,
                state,
                next_pan,
                next_tilt,
                terminal=True,
            )
            continue
        next_state = agent.state_index(next_bearing, next_pan, next_tilt)
        if algorithm == "sarsa":
            next_action = agent.select_action(next_state, next_pan, next_tilt, epsilon)
            agent.update(
                state,
                action,
                reward,
                next_state,
                next_pan,
                next_tilt,
                next_action=next_action,
            )
            pending_action = next_action
        else:
            agent.update(
                state,
                action,
                reward,
                next_state,
                next_pan,
                next_tilt,
            )

    return _metrics("q_learning", errors, hold_steps, limit_violations)


def train_agent(
    agent: TabularQAgent,
    bearings: list[DesiredBearing],
    *,
    episodes: int = DEFAULT_TRAIN_EPISODES,
    dt: float = DEFAULT_DT_S,
    seed: int = 530,
    algorithm: str = "q_learning",
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
) -> TabularQAgent:
    """Train in place. Epsilon decays linearly across episodes."""

    if episodes < 1:
        raise ValueError("episodes must be positive")
    for episode in range(episodes):
        if episodes == 1:
            epsilon = epsilon_end
        else:
            mix = episode / (episodes - 1)
            epsilon = epsilon_start + (epsilon_end - epsilon_start) * mix
        run_episode(
            agent,
            bearings,
            dt=dt,
            seed=seed,
            epsilon=epsilon,
            train=True,
            algorithm=algorithm,
        )
    return agent


def compare_with_pid(
    bearings: list[DesiredBearing],
    *,
    dt: float = DEFAULT_DT_S,
    seed: int = 530,
    train_episodes: int = DEFAULT_TRAIN_EPISODES,
) -> tuple[ControllerMetrics, ControllerMetrics]:
    """Train a greedy Q policy on these bearings and score it against PID.

    Both rollouts start from the same plant seed. PID stays the controller of
    record; this comparison does not replace it.
    """

    agent = TabularQAgent(seed=seed)
    train_agent(agent, bearings, episodes=train_episodes, dt=dt, seed=seed)
    q_metrics = run_episode(agent, bearings, dt=dt, seed=seed, epsilon=0.0, train=False)
    pid_metrics = _run_pid_episode(bearings, dt=dt, seed=seed)
    return pid_metrics, q_metrics


def _run_pid_episode(
    bearings: list[DesiredBearing],
    *,
    dt: float,
    seed: int,
) -> ControllerMetrics:
    plant = TwoAxisPlant(seed=seed, observation_stddev_rad=0.0)
    controller = BoundedPID()
    controller.set_mode(ControlMode.ACTIVE)
    errors: list[float] = []
    hold_steps = 0
    limit_violations = 0
    for bearing in bearings:
        now = bearing.timestamp_s
        measured_pan, measured_tilt = plant.measure()
        command = controller.update(bearing, measured_pan, measured_tilt, now)
        if command.mode is ControlMode.HOLD:
            hold_steps += 1
        limit_violations += int(
            command.pan_rad < controller.pan_min_rad or command.pan_rad > controller.pan_max_rad
        )
        limit_violations += int(
            command.tilt_rad < controller.tilt_min_rad or command.tilt_rad > controller.tilt_max_rad
        )
        plant_state = plant.step(command, dt)
        limit_violations += _state_violations(plant, plant_state.pan_rad, plant_state.tilt_rad)
        if command.mode is ControlMode.ACTIVE:
            errors.append(
                abs(bearing.pan_rad - plant.pan_rad) + abs(bearing.tilt_rad - plant.tilt_rad)
            )
    return _metrics("pid", errors, hold_steps, limit_violations)


def _metrics(
    name: str,
    errors: list[float],
    hold_steps: int,
    limit_violations: int,
) -> ControllerMetrics:
    if errors:
        mean_error = sum(errors) / len(errors)
        final_error = errors[-1]
    else:
        mean_error = 0.0
        final_error = 0.0
    return ControllerMetrics(
        name=name,
        mean_abs_error_rad=mean_error,
        final_abs_error_rad=final_error,
        hold_steps=hold_steps,
        limit_violations=limit_violations,
    )


def _command_violations(agent: TabularQAgent, command: JointCommand) -> int:
    violations = int(command.pan_rad < agent.pan_min_rad or command.pan_rad > agent.pan_max_rad)
    violations += int(command.tilt_rad < agent.tilt_min_rad or command.tilt_rad > agent.tilt_max_rad)
    return violations


def _state_violations(plant: TwoAxisPlant, pan_rad: float, tilt_rad: float) -> int:
    violations = int(pan_rad < plant.pan_min_rad - 1e-9 or pan_rad > plant.pan_max_rad + 1e-9)
    violations += int(tilt_rad < plant.tilt_min_rad - 1e-9 or tilt_rad > plant.tilt_max_rad + 1e-9)
    return violations


def _bearing_is_fresh(
    bearing: DesiredBearing | None,
    now_s: float,
    stale_after_s: float,
) -> bool:
    if bearing is None or not bearing.valid:
        return False
    if not math.isfinite(bearing.timestamp_s):
        return False
    if not math.isfinite(bearing.pan_rad) or not math.isfinite(bearing.tilt_rad):
        return False
    return now_s - bearing.timestamp_s <= stale_after_s


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)
