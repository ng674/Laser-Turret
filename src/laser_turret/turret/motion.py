"""Independent motor-only worker. Inference cannot renew its command lease.

Imports no detector, learned model, camera or optical controller. All real port
opening is confined to the explicitly started child process. The parent sends
timestamped commands; expired input disables torque and latches a fault.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from typing import Any

from ..control.pid import ControlMode, JointCommand
from .config import ServoSettings
from .geometry import AxisMapping
from .servo_bus import JointState, ServoBus, ServoFault, TurretServos


@dataclass
class MotorLease:
    limits: tuple[tuple[float, float], tuple[float, float]]
    max_rate_rad_s: float
    timeout_s: float = 0.30
    enabled: bool = False
    last_sequence: int = -1
    updated_s: float | None = None
    expires_s: float | None = None
    target: tuple[float, float] | None = None
    held: bool = True
    max_accel_rad_s2: float | None = None
    velocity: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if self.max_accel_rad_s2 is not None and (
            not math.isfinite(self.max_accel_rad_s2) or self.max_accel_rad_s2 <= 0
        ):
            raise ValueError("motor acceleration must be finite and positive")
        values = [self.max_rate_rad_s, self.timeout_s, *(v for pair in self.limits for v in pair)]
        if not all(math.isfinite(v) for v in values) or self.max_rate_rad_s <= 0:
            raise ValueError("motor lease limits/rate must be finite and positive")
        if not 0 < self.timeout_s <= 0.30 or any(lo >= hi for lo, hi in self.limits):
            raise ValueError("invalid motor lease/travel bounds")

    def accept(self, command: JointCommand, observed_s: float, now_s: float) -> None:
        numbers = (
            command.timestamp_s,
            command.expiry_s,
            command.pan_rad,
            command.tilt_rad,
            observed_s,
            now_s,
        )
        if not all(math.isfinite(v) for v in numbers):
            raise ServoFault("nonfinite motor command")
        if not isinstance(command.sequence, int) or command.sequence <= self.last_sequence:
            raise ServoFault("replayed/out-of-order motor command")
        if not command.timestamp_s <= now_s < command.expiry_s:
            raise ServoFault("future or expired motor command")
        if command.expiry_s - command.timestamp_s > self.timeout_s + 1e-6:
            raise ServoFault("motor command lease too long")
        if not observed_s <= now_s or (
            command.mode is ControlMode.ACTIVE and now_s - observed_s > 0.150
        ):
            raise ServoFault("stale or future observation")
        if command.mode not in (ControlMode.ACTIVE, ControlMode.HOLD):
            raise ServoFault("invalid motor command mode")
        if any(
            not lo <= goal <= hi
            for goal, (lo, hi) in zip((command.pan_rad, command.tilt_rad), self.limits, strict=True)
        ):
            raise ServoFault("motor command outside configured travel")
        self.last_sequence = command.sequence
        self.updated_s = now_s
        self.expires_s = command.expiry_s
        self.held = command.mode is ControlMode.HOLD
        if self.held:
            self.velocity = (0.0, 0.0)
        self.target = command.pan_rad, command.tilt_rad

    def expired(self, now_s: float) -> bool:
        return (
            self.updated_s is None
            or now_s - self.updated_s >= self.timeout_s
            or (self.expires_s is not None and now_s >= self.expires_s)
        )

    def step(self, current: tuple[float, float], dt: float) -> tuple[float, float]:
        if not 0 < dt <= 0.06:
            raise ServoFault("motor worker missed its deadline")
        if self.held or self.target is None:
            self.velocity = (0.0, 0.0)
            return current
        if self.max_accel_rad_s2 is not None:
            acceleration = self.max_accel_rad_s2
            positions, velocities = [], []
            for position, goal, velocity in zip(current, self.target, self.velocity, strict=True):
                error = goal - position
                desired = (
                    math.copysign(
                        min(self.max_rate_rad_s, math.sqrt(2 * acceleration * abs(error))), error
                    )
                    if error
                    else 0.0
                )
                change = acceleration * dt
                velocity += max(-change, min(change, desired - velocity))
                following = position + velocity * dt
                if error == 0 or (goal - following) * error < 0:
                    following, velocity = goal, 0.0
                positions.append(following)
                velocities.append(velocity)
            self.velocity = tuple(velocities)
            return tuple(positions)
        reach = self.max_rate_rad_s * dt
        return tuple(
            p + max(-reach, min(reach, goal - p))
            for p, goal in zip(current, self.target, strict=True)
        )


def soft_limits(pan: AxisMapping, tilt: AxisMapping, settings: ServoSettings):
    return tuple(
        (max(axis.limits_rad[0], -math.radians(span)), min(axis.limits_rad[1], math.radians(span)))
        for axis, span in zip(
            (pan, tilt), (settings.soft_pan_limit_deg, settings.soft_tilt_limit_deg), strict=True
        )
    )


def motor_loop(
    connection: Any,
    servos: TurretServos,
    lease: MotorLease,
    *,
    clock=time.monotonic,
    sleep=time.sleep,
) -> None:
    """Testable worker loop; caller owns serial creation/closure."""
    current_state = servos.read()
    current = (current_state.pan_rad, current_state.tilt_rad)
    connection.send({"status": "ready", "state": asdict(current_state)})
    previous = clock()
    next_feedback_s = previous
    was_held = True
    try:
        while True:
            began = clock()
            while connection.poll():
                message = connection.recv()
                kind = message.get("kind")
                if kind == "stop":
                    return
                if kind == "enable":
                    if lease.enabled:
                        continue
                    # No queued motion can enable torque. Enable is an explicit operator action.
                    if not 0 <= clock() - message["time_s"] <= lease.timeout_s:
                        raise ServoFault("stale manual enable")
                    state = servos.read()
                    current = state.pan_rad, state.tilt_rad
                    if any(
                        not lo <= p <= hi for p, (lo, hi) in zip(current, lease.limits, strict=True)
                    ):
                        raise ServoFault("start position outside conservative soft travel")
                    servos.enable()
                    lease.enabled = True
                    lease.updated_s = clock()
                    lease.expires_s = lease.updated_s + lease.timeout_s
                    lease.held = True
                    was_held = True
                    connection.send({"status": "enabled"})
                elif kind == "command":
                    if not lease.enabled:
                        raise ServoFault("motion requested before manual enable")
                    lease.accept(message["command"], message["observed_s"], clock())
                else:
                    raise ServoFault("unknown worker message")
            now = clock()
            if lease.enabled and lease.expired(now):
                raise ServoFault("motor command lease expired; explicit restart required")
            state = servos.read()  # compact feedback; all health guards run independently
            # Keep IPC below the minimum pipe capacity during a full lease.
            # A stalled inference/UI must not block the motor watchdog on telemetry.
            if now >= next_feedback_s:
                connection.send({"status": "feedback", "state": asdict(state)})
                next_feedback_s = now + 0.04
            if lease.enabled:
                if lease.held:
                    if not was_held:
                        # Stop pursuing the previous goal on target loss; hold measured joints.
                        current = state.pan_rad, state.tilt_rad
                        servos.command(*current)
                else:
                    if was_held:
                        current = state.pan_rad, state.tilt_rad
                    current = lease.step(current, min(0.02, max(1e-6, now - previous)))
                    servos.command(*current)
                was_held = lease.held
            previous = now
            sleep(max(0, 0.02 - (clock() - began)))
    finally:
        if servos.enabled:
            servos.disable()


def _worker(
    connection: Any,
    path: str,
    settings: ServoSettings,
    pan: AxisMapping,
    tilt: AxisMapping,
    speed: int,
) -> None:
    from .serial_port import SerialPort

    port = None
    try:
        port = SerialPort(path, settings.baudrate)
        servos = TurretServos(
            ServoBus(port),
            pan,
            tilt,
            speed_steps_s=speed,
            acceleration=settings.acceleration,
            voltage_max_v=settings.voltage_max_v,
        )
        servos.preflight()
        lease = MotorLease(
            soft_limits(pan, tilt, settings),
            speed * 2 * math.pi / 4096,
            timeout_s=settings.command_timeout_s,
            max_accel_rad_s2=6.0,
        )
        motor_loop(connection, servos, lease)
    except BaseException as error:  # noqa: BLE001 -- report faults including interruption
        try:
            connection.send({"status": "fault", "reason": str(error)})
        except (EOFError, OSError):
            pass
    finally:
        if port is not None:
            port.close()
        connection.close()


class SupervisedJoints:
    """Parent-side adapter. Construct only after model/camera/calibration checks."""

    def __init__(
        self,
        path: str,
        settings: ServoSettings,
        pan: AxisMapping,
        tilt: AxisMapping,
        speed: int,
        *,
        log=lambda record: None,
    ) -> None:
        self.limits = soft_limits(pan, tilt, settings)
        self.enabled = False
        self._state: JointState | None = None
        self._fault: str | None = None
        self._sequence = 0
        self.settings = settings
        self.log = log
        ctx = mp.get_context("spawn")
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=_worker, args=(child, path, settings, pan, tilt, speed))
        self.process.start()
        child.close()
        try:
            deadline = time.monotonic() + 10
            while self._state is None and time.monotonic() < deadline:
                self._drain()
                time.sleep(0.01)
            if self._state is None:
                raise ServoFault("motor worker did not become ready")
        except BaseException:
            self.close()
            raise

    def _drain(self) -> None:
        while self.connection.poll():
            try:
                message = self.connection.recv()
            except (EOFError, OSError) as error:
                self.enabled = False
                raise ServoFault("motor worker disconnected") from error
            if message["status"] == "fault":
                self._fault = message["reason"]
                self.enabled = False
                raise ServoFault(self._fault)
            if "state" in message:
                self._state = JointState(**message["state"])
            if message["status"] == "enabled":
                self.enabled = True
            self.log({"event": "motor_worker", **message})
        if not self.process.is_alive():
            raise ServoFault("motor worker exited")

    def read(self) -> JointState:
        self._drain()
        if self._state is None or time.monotonic() - self._state.time_s > 0.30:
            raise ServoFault("motor feedback is stale")
        return self._state

    def enable(self) -> None:
        self.connection.send({"kind": "enable", "time_s": time.monotonic()})

    def command_observed(
        self, pan: float, tilt: float, observed_s: float, mode: ControlMode = ControlMode.ACTIVE
    ) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        self._sequence += 1
        command = JointCommand(
            self._sequence, now, now + self.settings.command_timeout_s, mode, pan, tilt
        )
        self.connection.send({"kind": "command", "command": command, "observed_s": observed_s})

    def command(self, pan: float, tilt: float) -> None:
        self.command_observed(pan, tilt, time.monotonic())

    def hold(self) -> None:
        state = self.read()
        self.command_observed(state.pan_rad, state.tilt_rad, time.monotonic(), ControlMode.HOLD)

    def close(self) -> None:
        self.enabled = False
        try:
            self.connection.send({"kind": "stop"})
        except (EOFError, OSError):
            pass
        self.connection.close()
        self.process.join(timeout=3)
        if self.process.is_alive():
            raise ServoFault("motor cleanup still running; disconnect E2 wall power")
