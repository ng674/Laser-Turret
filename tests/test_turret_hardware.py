"""Turret hardware drivers against the real Pico firmware logic and a fake servo bus."""

import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
NUMPY_AVAILABLE = importlib.util.find_spec("numpy") is not None

from laser_turret.turret.light import LightFault, PicoLight  # noqa: E402
from laser_turret.turret.servo_bus import (  # noqa: E402
    REG_GOAL,
    ServoBus,
    ServoFault,
    TurretServos,
    checksum,
    find_status,
    instruction_packet,
    sync_write_packet,
)

sys.path.insert(0, str(REPOSITORY / "hardware" / "pico_control"))
from switch_controller import Controller  # noqa: E402

if NUMPY_AVAILABLE:
    from laser_turret.turret.geometry import AxisMapping, load_axis_mappings


class Pin:
    def __init__(self) -> None:
        self.level = 0
        self.history: list[int] = []

    def value(self, level=None):
        if level is not None:
            self.level = level
            self.history.append(level)
        return self.level


class FirmwareTransport:
    """Feeds each host line to the real firmware ``Controller`` and returns its JSON reply."""

    def __init__(self) -> None:
        self.ticks = 0
        self.pin = Pin()
        self.controller = Controller(
            self.pin, lambda: self.ticks, lambda a, b: ((a - b + 512) % 1024) - 512
        )
        self.replies: list[bytes] = [b"MicroPython boot noise"]
        self.sent: list[str] = []

    def write(self, data: bytes, timeout_s: float = 0.5) -> None:
        for line in data.decode().splitlines():
            self.sent.append(line)
            self.replies.append(json.dumps(self.controller.command(line)).encode())

    def readline(self, timeout_s: float):
        return self.replies.pop(0) if self.replies else None

    def flush_input(self) -> None:
        self.replies.clear()

    def advance(self, milliseconds: int) -> None:
        self.ticks += milliseconds
        self.controller.step()


class PicoLightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.wire = FirmwareTransport()
        self.light = PicoLight(self.wire, pulse_ms=50, clock=lambda: 0.0)

    def test_connect_checks_firmware_and_leaves_the_output_off(self) -> None:
        status = self.light.connect()
        self.assertEqual(status["version"], "pico-cutoff-1")
        self.assertEqual(self.wire.sent, ["STATUS", "OFF"])
        self.assertFalse(self.light.armed)
        self.assertEqual(self.wire.pin.level, 0)

    def test_arm_heartbeat_pulse_then_off(self) -> None:
        self.light.connect()
        self.light.arm()
        self.wire.advance(100)
        self.light.heartbeat()
        self.light.pulse()
        self.assertEqual(self.wire.pin.level, 1)
        self.wire.advance(50)
        self.assertEqual(self.wire.pin.level, 0)  # the firmware ends the pulse itself
        self.assertEqual(self.light.pulses, 1)
        self.light.off()
        self.assertFalse(self.wire.controller.armed)

    def test_missed_heartbeat_disarms_and_stops_the_host(self) -> None:
        self.light.connect()
        self.light.arm()
        self.wire.advance(300)  # longer than the 250 ms heartbeat window
        with self.assertRaisesRegex(LightFault, "disarmed"):
            self.light.heartbeat()
        self.assertFalse(self.light.armed)
        with self.assertRaises(LightFault):
            self.light.pulse()
        self.assertEqual(self.wire.pin.history.count(1), 0)

    def test_firmware_refusal_raises_and_turns_off(self) -> None:
        self.light.connect()
        self.light.arm()
        self.light.pulse()
        with self.assertRaisesRegex(LightFault, "refused"):
            self.light.pulse()  # second pulse while the first is still on
        self.assertFalse(self.wire.controller.armed)
        self.assertEqual(self.wire.pin.level, 0)
        self.assertEqual(self.wire.sent[-1], "OFF")

    def test_pulse_length_is_capped_like_the_firmware(self) -> None:
        with self.assertRaises(ValueError):
            PicoLight(self.wire, pulse_ms=150)

    def test_wrong_firmware_is_refused(self) -> None:
        class Impostor(FirmwareTransport):
            def write(self, data, timeout_s=0.5):
                self.replies.append(b'{"ok": true, "version": "other", "heartbeat_ms": 250}')

        with self.assertRaisesRegex(LightFault, "firmware"):
            PicoLight(Impostor(), pulse_ms=50).connect()


class FakeServo:
    def __init__(self, servo_id: int, position: int) -> None:
        self.id = servo_id
        self.registers = {
            18: 4, 30: 1, 33: 0, 65: 0, 62: 120, 63: 30, 40: 0,
            9: (0).to_bytes(2, "little"), 11: (4095).to_bytes(2, "little"),
            56: position.to_bytes(2, "little"),
        }
        self.goal: int | None = None


class FakeServoTransport:
    """Answers READ/WRITE packets like an ST3215 pair and records SYNC WRITE goals."""

    def __init__(self, servos: dict[int, FakeServo]) -> None:
        self.servos = servos
        self.pending = b""
        self.packets: list[bytes] = []

    def flush_input(self) -> None:
        self.pending = b""

    def write(self, data: bytes, timeout_s: float = 0.5) -> None:
        self.packets.append(data)
        servo_id, instruction = data[2], data[4]
        params = data[5:-1]
        if servo_id == 254 and instruction == 0x83:
            address, size = params[0], params[1]
            for index in range(2, len(params), size + 1):
                servo = self.servos[params[index]]
                payload = params[index + 1 : index + 1 + size]
                if address == REG_GOAL:
                    servo.goal = int.from_bytes(payload[:2], "little")
            return
        servo = self.servos[servo_id]
        if instruction == 2:
            address, size = params
            if address == 56 and size == 15:
                position = servo.registers[56]
                reply = position + bytes([0, 0, 0, 0, servo.registers[62], servo.registers[63], 0,
                                          servo.registers[65], 0, 0, 0, 0, 0])
            else:
                value = servo.registers[address]
                reply = value if isinstance(value, bytes) else bytes([value])
                reply = reply[:size]
        else:
            servo.registers[params[0]] = params[1] if len(params) == 2 else bytes(params[1:])
            reply = b""
        body = bytes([servo_id, len(reply) + 2, 0, *reply])
        self.pending += b"\xff\xff" + body + bytes([checksum(body)])

    def read(self, timeout_s: float) -> bytes:
        data, self.pending = self.pending, b""
        return data


class PacketTests(unittest.TestCase):
    def test_packets_match_the_bench_protocol(self) -> None:
        # Read 2 bytes of present position (56) from servo 1: checksum ~(1+4+2+56+2).
        self.assertEqual(instruction_packet(1, 2, [56, 2]), bytes.fromhex("ffff01040238 02be"))
        packet = sync_write_packet(42, {2: [1, 2], 1: [3, 4]})
        self.assertEqual(packet[:7], bytes([0xFF, 0xFF, 254, 10, 0x83, 42, 2]))
        self.assertEqual(sum(packet[2:]) & 0xFF, 0xFF)
        with self.assertRaises(ValueError):
            sync_write_packet(42, {1: [1], 2: [1, 2]})

    def test_status_parsing_and_error_byte(self) -> None:
        body = bytes([2, 4, 0, 0x34, 0x12])
        frame = b"\x00\xff\xff" + body + bytes([checksum(body)])
        self.assertEqual(find_status(frame, 2), b"\x34\x12")
        self.assertIsNone(find_status(frame, 1))
        bad = bytes([2, 2, 0x20])
        with self.assertRaises(ServoFault):
            find_status(b"\xff\xff" + bad + bytes([checksum(bad)]), 2)


@unittest.skipUnless(NUMPY_AVAILABLE, "numpy is an optional dependency")
class TurretServoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pan, self.tilt = load_axis_mappings(
            REPOSITORY / "hardware" / "bench" / "servo_roles.json", pan_sign=1, tilt_sign=1
        )
        self.fakes = {2: FakeServo(2, 1869), 1: FakeServo(1, 1712)}
        self.transport = FakeServoTransport(self.fakes)
        self.servos = TurretServos(ServoBus(self.transport), self.pan, self.tilt, speed_steps_s=569)

    def test_roles_file_gives_the_checked_envelope(self) -> None:
        self.assertEqual((self.pan.servo_id, self.tilt.servo_id), (2, 1))
        low, high = self.pan.limits_rad
        self.assertAlmostEqual(math.degrees(low), -40.0, delta=0.1)
        self.assertAlmostEqual(math.degrees(high), 40.0, delta=0.1)
        low, high = self.tilt.limits_rad
        self.assertAlmostEqual(math.degrees(low), -24.9, delta=0.2)
        self.assertAlmostEqual(math.degrees(high), 25.0, delta=0.2)

    def test_preflight_enable_command_and_read(self) -> None:
        report = self.servos.preflight()
        self.assertEqual([item["id"] for item in report], [2, 1])
        self.servos.enable()
        self.assertEqual(self.fakes[2].registers[40], 1)
        targets = self.servos.command(math.radians(10.0), math.radians(-90.0))
        self.assertEqual(targets[0], self.fakes[2].goal)
        self.assertEqual(self.fakes[2].goal, 1869 + round(10 * 4096 / 360))
        self.assertEqual(self.fakes[1].goal, self.tilt.min_steps)  # clamped to the envelope
        state = self.servos.read()
        self.assertAlmostEqual(state.pan_rad, 0.0)
        self.servos.disable()
        self.assertEqual(self.fakes[2].registers[40], 0)

    def test_unhealthy_servo_is_refused(self) -> None:
        self.fakes[1].registers[62] = 90  # 9.0 V
        with self.assertRaisesRegex(ServoFault, "voltage"):
            self.servos.preflight()
        self.fakes[1].registers[62] = 120
        self.fakes[2].registers[56] = (1000).to_bytes(2, "little")  # outside the envelope
        with self.assertRaisesRegex(ServoFault, "outside"):
            self.servos.preflight()

    def test_commands_need_torque_and_reads_check_health(self) -> None:
        with self.assertRaises(ServoFault):
            self.servos.command(0.0, 0.0)
        self.fakes[2].registers[65] = 32
        with self.assertRaisesRegex(ServoFault, "status"):
            self.servos.read()

    def test_axis_mapping_sign_and_validation(self) -> None:
        flipped = AxisMapping(2, 1869, 1414, 2324, sign=-1)
        self.assertLess(flipped.to_steps(math.radians(5.0)), 1869)
        self.assertAlmostEqual(flipped.to_rad(flipped.to_steps(0.1)), 0.1, places=2)
        with self.assertRaises(ValueError):
            AxisMapping(2, 1869, 1414, 2324, sign=0)
        with self.assertRaises(ValueError):
            TurretServos(ServoBus(self.transport), self.pan, self.tilt, speed_steps_s=2000)


if __name__ == "__main__":
    unittest.main()
