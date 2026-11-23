"""MuJoCo implementation of the bounded two-axis simulation plant."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..control.pid import ControlMode, JointCommand
from .plant import PlantState


def default_model_path() -> Path:
    """Return the repository's simplified V8 MJCF path."""

    return Path(__file__).resolve().parents[3] / "simulation" / "mujoco" / "turret.xml"


class MujocoPlant:
    """Two-axis servo plant backed by MuJoCo.

    MuJoCo remains an optional dependency. Constructing this class without the
    simulation extra installed raises a focused runtime error; importing the core
    package remains dependency-free.
    """

    def __init__(self, model_path: Path | None = None) -> None:
        try:
            import mujoco
        except ImportError as error:
            raise RuntimeError(
                "MuJoCo is required; install it with python -m pip install -e '.[sim,dev]'"
            ) from error
        self._mj: Any = mujoco
        self.model_path = (model_path or default_model_path()).resolve()
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self._pan_joint = self._required_id(mujoco.mjtObj.mjOBJ_JOINT, "pan")
        self._tilt_joint = self._required_id(mujoco.mjtObj.mjOBJ_JOINT, "tilt")
        self._pan_actuator = self._required_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "pan_servo_position")
        self._tilt_actuator = self._required_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "tilt_servo_position")
        self._pan_qpos = int(self.model.jnt_qposadr[self._pan_joint])
        self._tilt_qpos = int(self.model.jnt_qposadr[self._tilt_joint])
        self._pan_dof = int(self.model.jnt_dofadr[self._pan_joint])
        self._tilt_dof = int(self.model.jnt_dofadr[self._tilt_joint])
        self._base_timestep = float(self.model.opt.timestep)
        self.reset()

    @property
    def time_s(self) -> float:
        return float(self.data.time)

    @property
    def pan_rad(self) -> float:
        return float(self.data.qpos[self._pan_qpos])

    @property
    def tilt_rad(self) -> float:
        return float(self.data.qpos[self._tilt_qpos])

    @property
    def pan_rate_rad_s(self) -> float:
        return float(self.data.qvel[self._pan_dof])

    @property
    def tilt_rate_rad_s(self) -> float:
        return float(self.data.qvel[self._tilt_dof])

    @property
    def pan_limits_rad(self) -> tuple[float, float]:
        return tuple(float(value) for value in self.model.jnt_range[self._pan_joint])

    @property
    def tilt_limits_rad(self) -> tuple[float, float]:
        return tuple(float(value) for value in self.model.jnt_range[self._tilt_joint])

    def reset(self, *, pan_rad: float = 0.0, tilt_rad: float = 0.0) -> PlantState:
        """Reset to a finite pose inside the MJCF limits."""

        if not math.isfinite(pan_rad) or not math.isfinite(tilt_rad):
            raise ValueError("initial joint positions must be finite")
        if not self.pan_limits_rad[0] <= pan_rad <= self.pan_limits_rad[1]:
            raise ValueError("initial pan is outside the model limits")
        if not self.tilt_limits_rad[0] <= tilt_rad <= self.tilt_limits_rad[1]:
            raise ValueError("initial tilt is outside the model limits")
        self._mj.mj_resetData(self.model, self.data)
        self.data.qpos[self._pan_qpos] = pan_rad
        self.data.qpos[self._tilt_qpos] = tilt_rad
        self.data.ctrl[self._pan_actuator] = pan_rad
        self.data.ctrl[self._tilt_actuator] = tilt_rad
        self._mj.mj_forward(self.model, self.data)
        return self._snapshot(ControlMode.DISABLED)

    def measure(self) -> tuple[float, float]:
        """Return the exact simulated pan and tilt observation."""

        return (self.pan_rad, self.tilt_rad)

    def step(self, command: JointCommand, dt: float) -> PlantState:
        """Advance the model while enforcing command expiry and safe modes."""

        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be a non-negative finite number")
        mode = self._effective_mode(command)
        if mode is ControlMode.DISABLED:
            self.data.qvel[self._pan_dof] = 0.0
            self.data.qvel[self._tilt_dof] = 0.0
            self.data.ctrl[self._pan_actuator] = self.pan_rad
            self.data.ctrl[self._tilt_actuator] = self.tilt_rad
            self.data.time += dt
            self._mj.mj_forward(self.model, self.data)
            return self._snapshot(mode)

        if mode is ControlMode.ACTIVE:
            self.data.ctrl[self._pan_actuator] = self._clamp(command.pan_rad, *self.pan_limits_rad)
            self.data.ctrl[self._tilt_actuator] = self._clamp(
                command.tilt_rad, *self.tilt_limits_rad
            )
        else:
            self.data.ctrl[self._pan_actuator] = self.pan_rad
            self.data.ctrl[self._tilt_actuator] = self.tilt_rad
        self._advance(dt)
        return self._snapshot(mode)

    def _required_id(self, object_type: Any, name: str) -> int:
        identifier = int(self._mj.mj_name2id(self.model, object_type, name))
        if identifier < 0:
            raise ValueError(f"MJCF is missing required object: {name}")
        return identifier

    def _effective_mode(self, command: JointCommand) -> ControlMode:
        if command.mode is ControlMode.DISABLED:
            return ControlMode.DISABLED
        finite = math.isfinite(command.pan_rad) and math.isfinite(command.tilt_rad)
        if command.mode is not ControlMode.ACTIVE or self.time_s > command.expiry_s or not finite:
            return ControlMode.HOLD
        return ControlMode.ACTIVE

    def _advance(self, dt: float) -> None:
        remaining = dt
        while remaining > 1e-12:
            step = min(self._base_timestep, remaining)
            self.model.opt.timestep = step
            self._mj.mj_step(self.model, self.data)
            remaining -= step
        self.model.opt.timestep = self._base_timestep

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return min(max(value, low), high)

    def _snapshot(self, mode: ControlMode) -> PlantState:
        pan_low, pan_high = self.pan_limits_rad
        tilt_low, tilt_high = self.tilt_limits_rad
        tolerance = 1e-6
        return PlantState(
            time_s=self.time_s,
            pan_rad=self.pan_rad,
            tilt_rad=self.tilt_rad,
            pan_rate_rad_s=self.pan_rate_rad_s,
            tilt_rate_rad_s=self.tilt_rate_rad_s,
            pan_at_limit=(
                self.pan_rad <= pan_low + tolerance or self.pan_rad >= pan_high - tolerance
            ),
            tilt_at_limit=(
                self.tilt_rad <= tilt_low + tolerance or self.tilt_rad >= tilt_high - tolerance
            ),
            applied_mode=mode,
        )
