"""Waveshare ST3215 bus-servo driver for the live turret.

Packet format, register addresses, and preflight limits follow the bench tools in
hardware/bench (servo_bench.py, servo_tracking_demo.py, servo_health.py), which
were checked on the assembled turret. Goal positions are clamped to the
bench-checked encoder envelope in servo_roles.json, and any fault disables torque.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from .geometry import AxisMapping

READ, WRITE, SYNC_WRITE = 2, 3, 0x83
BROADCAST_ID = 254
REG_PHASE, REG_RESOLUTION, REG_MODE = 18, 30, 33
REG_MIN_LIMIT, REG_MAX_LIMIT = 9, 11
REG_TORQUE, REG_ACCELERATION, REG_GOAL = 40, 41, 42
REG_POSITION, REG_VOLTAGE, REG_TEMPERATURE, REG_STATUS = 56, 62, 63, 65
VOLTAGE_RANGE_V = (10.0, 12.6)
MAX_TEMPERATURE_C = 50


class ServoFault(RuntimeError):
    pass


class ByteTransport(Protocol):
    def write(self, data: bytes, timeout_s: float = ...) -> None: ...

    def read(self, timeout_s: float) -> bytes: ...

    def flush_input(self) -> None: ...


def checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def instruction_packet(servo_id: int, instruction: int, params: Sequence[int]) -> bytes:
    body = bytes([servo_id, len(params) + 2, instruction, *params])
    return b"\xff\xff" + body + bytes([checksum(body)])


def sync_write_packet(address: int, values: Mapping[int, Sequence[int]]) -> bytes:
    """Vendor SYNC WRITE: one broadcast packet, equal payload per servo, no reply."""

    if not values or any(not 1 <= servo_id <= 253 for servo_id in values):
        raise ValueError("invalid synchronous-write ids")
    sizes = {len(data) for data in values.values()}
    if len(sizes) != 1 or not 1 <= next(iter(sizes)) <= 64:
        raise ValueError("synchronous-write payloads must share one size of 1-64 bytes")
    params = [address, next(iter(sizes))]
    for servo_id, data in values.items():
        params.extend([servo_id, *data])
    if len(params) + 2 > 255:
        raise ValueError("synchronous packet too long")
    body = bytes([BROADCAST_ID, len(params) + 2, SYNC_WRITE, *params])
    return b"\xff\xff" + body + bytes([checksum(body)])


def find_status(data: bytes, servo_id: int) -> bytes | None:
    """Parameters of the first valid status packet from ``servo_id`` in ``data``."""

    for index in range(len(data) - 5):
        if data[index : index + 3] != bytes([0xFF, 0xFF, servo_id]):
            continue
        length = data[index + 3]
        frame = data[index : index + length + 4]
        if len(frame) == length + 4 and sum(frame[2:]) & 0xFF == 0xFF:
            if frame[4]:
                raise ServoFault(f"servo {servo_id} reported error {frame[4]}")
            return frame[5:-1]
    return None


def u16(value: int) -> list[int]:
    return list(int(value).to_bytes(2, "little"))


@dataclass(frozen=True, slots=True)
class ServoFeedback:
    position: int
    voltage_v: float
    temperature_c: int
    status: int
    moving: int


def decode_feedback(reply: bytes) -> ServoFeedback:
    if len(reply) != 15:
        raise ServoFault("incomplete feedback block")
    return ServoFeedback(
        position=int.from_bytes(reply[0:2], "little"),
        voltage_v=reply[6] / 10.0,
        temperature_c=reply[7],
        status=reply[9],
        moving=reply[10],
    )


class ServoBus:
    def __init__(self, transport: ByteTransport, *, timeout_s: float = 0.1) -> None:
        self.transport = transport
        self.timeout_s = timeout_s

    def request(self, servo_id: int, instruction: int, params: Sequence[int]) -> bytes:
        self.transport.flush_input()
        self.transport.write(instruction_packet(servo_id, instruction, params))
        data = b""
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            data += self.transport.read(max(0.0, deadline - time.monotonic()))
            reply = find_status(data, servo_id)
            if reply is not None:
                return reply
        raise TimeoutError(f"servo {servo_id} did not respond")

    def read(self, servo_id: int, address: int, size: int = 1) -> int:
        reply = self.request(servo_id, READ, [address, size])
        if len(reply) != size:
            raise ServoFault("unexpected response length")
        return int.from_bytes(reply, "little")

    def write(self, servo_id: int, address: int, data: Sequence[int]) -> None:
        self.request(servo_id, WRITE, [address, *data])

    def sync_write(self, address: int, values: Mapping[int, Sequence[int]]) -> None:
        self.transport.write(sync_write_packet(address, values))

    def feedback(self, servo_id: int) -> ServoFeedback:
        return decode_feedback(self.request(servo_id, READ, [REG_POSITION, 15]))


@dataclass(frozen=True, slots=True)
class JointState:
    time_s: float
    pan_rad: float
    tilt_rad: float
    pan_steps: int
    tilt_steps: int
    pan_at_limit: bool
    tilt_at_limit: bool


class TurretServos:
    """Pan/tilt pair: preflight, staged torque enable, bounded goals, health checks."""

    def __init__(
        self,
        bus: ServoBus,
        pan: AxisMapping,
        tilt: AxisMapping,
        *,
        speed_steps_s: int,
        acceleration: int = 50,
        voltage_max_v: float = 12.6,
        clock=time.monotonic,
    ) -> None:
        if not 50 <= speed_steps_s <= 750:
            raise ValueError("speed must be 50-750 steps/s (the bench-checked range)")
        if not 1 <= acceleration <= 254:
            raise ValueError("acceleration must be 1-254")
        if not math.isfinite(voltage_max_v) or not 10 <= voltage_max_v <= 12.7:
            raise ValueError("unsupported reported-voltage cutoff")
        self.bus = bus
        self.pan = pan
        self.tilt = tilt
        self.speed_steps_s = speed_steps_s
        self.acceleration = acceleration
        self.voltage_range_v = (10.0, voltage_max_v)
        self.clock = clock
        self.enabled = False

    @property
    def axes(self) -> tuple[AxisMapping, AxisMapping]:
        return self.pan, self.tilt

    def _temperature(self, servo_id: int, first: int) -> int:
        # Same rule as servo_health.validated_temperature: confirm a suspect sample.
        if first < MAX_TEMPERATURE_C or first >= 70:
            return first
        samples = [first] + [self.bus.read(servo_id, REG_TEMPERATURE) for _ in range(4)]
        return max(samples) if max(samples) >= 70 else sorted(samples)[2]

    def preflight(self) -> list[dict[str, object]]:
        """Refuse to start unless both servos match the bench-checked configuration."""

        report = []
        for axis in self.axes:
            sid = axis.servo_id
            state = {
                "id": sid,
                "mode": self.bus.read(sid, REG_MODE),
                "resolution": self.bus.read(sid, REG_RESOLUTION),
                "phase": self.bus.read(sid, REG_PHASE),
                "status": self.bus.read(sid, REG_STATUS),
                "voltage_v": self.bus.read(sid, REG_VOLTAGE) / 10.0,
                "temperature_c": self._temperature(sid, self.bus.read(sid, REG_TEMPERATURE)),
                "position": self.bus.read(sid, REG_POSITION, 2),
                "min_limit": self.bus.read(sid, REG_MIN_LIMIT, 2),
                "max_limit": self.bus.read(sid, REG_MAX_LIMIT, 2),
                "torque": self.bus.read(sid, REG_TORQUE),
            }
            report.append(state)
            problems = []
            if state["mode"] != 0 or state["resolution"] != 1 or not int(state["phase"]) & 4:
                problems.append("unexpected mode/resolution/speed units")
            if state["status"] != 0:
                problems.append(f"status {state['status']}")
            if not self.voltage_range_v[0] <= float(state["voltage_v"]) <= self.voltage_range_v[1]:
                problems.append(f"voltage {state['voltage_v']} V")
            if state["torque"] != 0:
                problems.append("torque already enabled; refusing to take over")
            if int(state["temperature_c"]) >= MAX_TEMPERATURE_C:
                problems.append(f"temperature {state['temperature_c']} C")
            if (
                not int(state["min_limit"])
                <= axis.min_steps
                < axis.max_steps
                <= int(state["max_limit"])
            ):
                problems.append("servo limits do not contain the checked envelope")
            if not axis.min_steps <= int(state["position"]) <= axis.max_steps:
                problems.append(f"position {state['position']} outside the checked envelope")
            if problems:
                raise ServoFault(f"servo {sid} not ready: " + "; ".join(problems))
        return report

    def enable(self) -> None:
        """Stage present position and speed, then enable torque (bench order)."""

        positions = [self.bus.read(axis.servo_id, REG_POSITION, 2) for axis in self.axes]
        for axis, position in zip(self.axes, positions, strict=True):
            self.bus.write(
                axis.servo_id,
                REG_ACCELERATION,
                [self.acceleration, *u16(position), 0, 0, *u16(self.speed_steps_s)],
            )
        self.enabled = True
        try:
            for axis in self.axes:
                try:
                    self.bus.write(axis.servo_id, REG_TORQUE, [1])
                except TimeoutError:
                    if self.bus.read(axis.servo_id, REG_TORQUE) != 1:
                        raise
        except BaseException:
            self.disable()
            raise

    def command(self, pan_rad: float, tilt_rad: float) -> tuple[int, int]:
        if not self.enabled:
            raise ServoFault("torque is not enabled")
        targets = (self.pan.to_steps(pan_rad), self.tilt.to_steps(tilt_rad))
        self.bus.sync_write(
            REG_GOAL,
            {
                axis.servo_id: [*u16(target), 0, 0, *u16(self.speed_steps_s)]
                for axis, target in zip(self.axes, targets, strict=True)
            },
        )
        return targets

    def read(self) -> JointState:
        """Feedback for both axes; raises ServoFault on any unhealthy reading."""

        feedback = [self.bus.feedback(axis.servo_id) for axis in self.axes]
        now = self.clock()
        for axis, item in zip(self.axes, feedback, strict=True):
            if item.status != 0:
                raise ServoFault(f"servo {axis.servo_id} status {item.status}")
            if not self.voltage_range_v[0] <= item.voltage_v <= self.voltage_range_v[1]:
                raise ServoFault(f"servo {axis.servo_id} voltage {item.voltage_v} V")
            if self._temperature(axis.servo_id, item.temperature_c) >= MAX_TEMPERATURE_C:
                raise ServoFault(f"servo {axis.servo_id} temperature {item.temperature_c} C")
            if not axis.min_steps <= item.position <= axis.max_steps:
                raise ServoFault(f"servo {axis.servo_id} left the checked envelope")
        pan_steps, tilt_steps = feedback[0].position, feedback[1].position
        return JointState(
            now,
            self.pan.to_rad(pan_steps),
            self.tilt.to_rad(tilt_steps),
            pan_steps,
            tilt_steps,
            self.pan.at_limit(pan_steps),
            self.tilt.at_limit(tilt_steps),
        )

    def disable(self) -> None:
        """Best effort: torque off on both axes."""

        self.enabled = False
        for axis in self.axes:
            try:
                self.bus.write(axis.servo_id, REG_TORQUE, [0])
            except Exception:  # noqa: BLE001, S110 - keep trying the other axis
                pass
