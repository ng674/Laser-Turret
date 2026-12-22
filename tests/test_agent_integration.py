"""Real saved PPO + scripted vision + actual protocol emulators; no real ports."""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from test_turret_hardware import FakeServo, FakeServoTransport

from laser_turret.control.pid import ControlMode, JointCommand
from laser_turret.detection.frame_source import FramePacket
from laser_turret.integration.vision_sim import CameraIntrinsics
from laser_turret.tracking.single_target import BoundingBox
from laser_turret.turret.app import (
    NoLight,
    SimulatedJoints,
    TurretRuntime,
    main,
    validate_hardware_ready,
)
from laser_turret.turret.config import LiveTurretConfig, ServoSettings, load_live_config
from laser_turret.turret.geometry import CameraGeometry, CameraMount, load_axis_mappings
from laser_turret.turret.motion import MotorLease, motor_loop, soft_limits
from laser_turret.turret.policies import load_policy_bundle
from laser_turret.turret.servo_bus import ServoBus, ServoFault, TurretServos
from laser_turret.turret.targets import parse_targets
from laser_turret.yolo_world import Detection

ROOT = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, dt):
        self.now += dt


class AgentIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.bundle = load_policy_bundle(ROOT / "models/skeet_ppo")
        cls.pan, cls.tilt = load_axis_mappings(
            ROOT / "hardware/bench/servo_roles.json", pan_sign=1, tilt_sign=1
        )

    def runtime(self, delay=0.01):
        clock = Clock()

        class Camera:
            frame = 0

            def read(self):
                clock.advance(1 / 30)
                self.frame += 1
                return FramePacket(
                    self.frame, clock.now - 100, clock.now, np.zeros((720, 1280, 3), dtype=np.uint8)
                )

            def close(self):
                pass

        class Detector:
            missing = False

            def set_classes(self, classes):
                self.classes = classes

            def detect(self, image):
                clock.advance(delay)
                return (
                    []
                    if self.missing
                    else [Detection(BoundingBox(630, 270, 40, 40), 0.95, "apple")]
                )

        detector = Detector()
        joints = SimulatedJoints(self.bundle, (self.pan.limits_rad, self.tilt.limits_rad), clock)
        light = NoLight()
        runtime = TurretRuntime(
            config=LiveTurretConfig(),
            mode="vision",
            targets=parse_targets("apple"),
            camera=Camera(),
            detector=detector,
            joints=joints,
            light=light,
            bundle=self.bundle,
            geometry=CameraGeometry(
                CameraIntrinsics.from_horizontal_fov(1280, 720, 70.4), CameraMount()
            ),
            tracker_kind="ppo",
            firing_kind="ppo",
            clock=clock,
        )
        return runtime, detector, clock

    def test_saved_ppo_runs_through_vision_and_holds_when_target_leaves(self):
        runtime, detector, _ = self.runtime()
        rows = [runtime.step() for _ in range(15)]
        self.assertTrue(any(row.command is not None for row in rows))
        self.assertFalse(any(row.pulsed for row in rows))
        detector.missing = True
        for _ in range(12):
            row = runtime.step()
            self.assertIsNone(row.command)
            self.assertIsNotNone(row.held)
        detector.missing = False
        rows = [runtime.step() for _ in range(12)]
        self.assertTrue(any(row.command is not None for row in rows))

    def test_real_ppo_outputs_translate_to_actual_bus_ids_homes_and_soft_bounds(self):
        runtime, _detector, _ = self.runtime()
        devices = {2: FakeServo(2, 1869), 1: FakeServo(1, 1712)}
        transport = FakeServoTransport(devices)
        servos = TurretServos(ServoBus(transport), self.pan, self.tilt, speed_steps_s=569)
        servos.preflight()
        servos.enable()
        axes = (self.pan, self.tilt)

        class EmulatedJoints:
            limits = soft_limits(axes[0], axes[1], ServoSettings())

            def read(self):
                return servos.read()

            def command(self, pan, tilt):
                servos.command(pan, tilt)

            def close(self):
                servos.disable()

        runtime.joints = EmulatedJoints()
        for _ in range(20):
            runtime.step()
        self.assertTrue(any(packet[2] == 254 for packet in transport.packets))
        self.assertTrue(1755 <= devices[2].goal <= 1983)
        self.assertTrue(1655 <= devices[1].goal <= 1769)
        self.assertTrue(any(packet[2] == 2 for packet in transport.packets))
        self.assertTrue(any(packet[2] == 1 for packet in transport.packets))
        servos.disable()

    def test_inference_delay_is_not_hidden_by_a_timestamp_taken_before_detection(self):
        runtime, _, _ = self.runtime(delay=0.20)
        rows = [runtime.step() for _ in range(12)]
        self.assertTrue(all(row.command is None for row in rows))
        self.assertTrue(all(row.held is not None for row in rows))

    def test_optical_hardware_mode_and_enable_flags_rejected_before_ports_open(self):
        with patch("laser_turret.turret.serial_port.SerialPort") as port:
            for args in (["--mode", "fire"], ["--enable-light"]):
                with self.assertRaises(SystemExit):
                    main(args)
            port.assert_not_called()

    def test_uncalibrated_motors_fail_before_hardware_or_model_loading(self):
        with patch("laser_turret.turret.serial_port.SerialPort") as port:
            with self.assertRaises(ValueError):
                main(
                    [
                        "--mode",
                        "motors",
                        "--servo-port",
                        "TEST_NOT_A_DEVICE",
                        "--config",
                        str(ROOT / "config/live_turret.toml"),
                    ]
                )
            port.assert_not_called()
        validate_hardware_ready(LiveTurretConfig(), "vision")

    def test_nonfinite_configuration_and_encoder_commands_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.toml"
            path.write_text("[geometry]\ncamera_yaw_deg = nan\n")
            with self.assertRaises(ValueError):
                load_live_config(path)
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                self.pan.to_steps(value)

    def test_explicit_local_voltage_allowance_and_strict_hard_travel(self):
        devices = {2: FakeServo(2, 1869), 1: FakeServo(1, 1712)}
        devices[2].registers[62] = 127
        transport = FakeServoTransport(devices)
        conservative = TurretServos(ServoBus(transport), self.pan, self.tilt, speed_steps_s=569)
        with self.assertRaisesRegex(ServoFault, "voltage"):
            conservative.preflight()
        configured = TurretServos(
            ServoBus(transport), self.pan, self.tilt, speed_steps_s=569, voltage_max_v=12.7
        )
        configured.preflight()
        devices[2].registers[56] = (2325).to_bytes(2, "little")
        with self.assertRaisesRegex(ServoFault, "envelope"):
            configured.read()

    def test_lease_rejects_stale_future_duplicate_and_out_of_bounds_commands(self):
        limits = soft_limits(self.pan, self.tilt, ServoSettings())
        for kind in ("stale", "future", "duplicate", "nan", "outside", "expired"):
            lease = MotorLease(limits, math.radians(50))
            command = JointCommand(1, 100, 100.2, ControlMode.ACTIVE, 0, 0)
            now = 100.01
            observed = 100
            if kind == "stale":
                observed = 99
            elif kind == "future":
                command = replace(command, timestamp_s=101, expiry_s=101.2)
            elif kind == "duplicate":
                lease.last_sequence = 1
            elif kind == "nan":
                command = replace(command, pan_rad=math.nan)
            elif kind == "outside":
                command = replace(command, pan_rad=math.radians(20))
            elif kind == "expired":
                now = 101
            with self.assertRaises(ServoFault):
                lease.accept(command, observed, now)

    def test_worker_disables_torque_if_parent_or_detector_stalls(self):
        clock = Clock()
        devices = {2: FakeServo(2, 1869), 1: FakeServo(1, 1712)}
        transport = FakeServoTransport(devices)
        servos = TurretServos(
            ServoBus(transport), self.pan, self.tilt, speed_steps_s=569, clock=clock
        )
        servos.preflight()

        class Connection:
            def __init__(self):
                self.messages = [{"kind": "enable", "time_s": 100.0}]
                self.sent = []

            def poll(self):
                return bool(self.messages)

            def recv(self):
                return self.messages.pop(0)

            def send(self, value):
                self.sent.append(value)
                # Bound actual IPC bytes, not the old 10 Hz message count.
                # Reserve 1 KiB of a 4 KiB pipe for framing/control traffic.
                from multiprocessing.reduction import ForkingPickler

                queued_bytes = sum(len(ForkingPickler.dumps(item)) + 4 for item in self.sent)
                if queued_bytes > 3072:
                    raise AssertionError("telemetry flooded before the command lease expired")

        lease = MotorLease(soft_limits(self.pan, self.tilt, ServoSettings()), math.radians(50))
        with self.assertRaisesRegex(ServoFault, "lease expired"):
            motor_loop(Connection(), servos, lease, clock=clock, sleep=clock.advance)
        self.assertEqual(devices[2].registers[40], 0)
        self.assertEqual(devices[1].registers[40], 0)

    def test_motor_worker_has_no_pico_or_policy_dependency(self):
        import ast

        path = ROOT / "src/laser_turret/turret/motion.py"
        tree = ast.parse(path.read_text())
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        self.assertFalse(
            any(
                name and any(word in name for word in ("policies", "ppo", "light", "yolo"))
                for name in imports
            )
        )

    def test_large_monotonic_timestamps_do_not_false_trip_lease_roundoff(self):
        lease = MotorLease(soft_limits(self.pan, self.tilt, ServoSettings()), math.radians(50))
        command = JointCommand(1, 644000.0, 644000.0 + 0.30, ControlMode.ACTIVE, 0.0, 0.0)
        lease.accept(command, 644000.0, 644000.0 + 0.001)
        self.assertFalse(lease.expired(644000.0 + 0.1))

    def test_corrupted_policy_bundle_is_refused_before_inference(self):
        import shutil

        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "policy"
            shutil.copytree(ROOT / "models/skeet_ppo", copy)
            with (copy / "tracker.pt").open("ab") as stream:
                stream.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_policy_bundle(copy)

    def test_partial_torque_enable_failure_disables_both_axes(self):
        devices = {2: FakeServo(2, 1869), 1: FakeServo(1, 1712)}
        bus = ServoBus(FakeServoTransport(devices))
        servos = TurretServos(bus, self.pan, self.tilt, speed_steps_s=569)
        servos.preflight()
        real_write = bus.write

        def fail_second_enable(sid, address, data):
            if sid == 1 and address == 40 and data == [1]:
                raise TimeoutError("second enable missing")
            real_write(sid, address, data)

        with (
            patch.object(bus, "write", side_effect=fail_second_enable),
            self.assertRaises(TimeoutError),
        ):
            servos.enable()
        self.assertEqual(devices[2].registers[40], 0)
        self.assertEqual(devices[1].registers[40], 0)
        self.assertFalse(servos.enabled)

    def test_camera_is_closed_if_motor_worker_setup_fails(self):
        from unittest.mock import Mock

        from laser_turret.turret.config import GeometrySettings

        camera = Mock()
        detector = Mock(device="cpu")
        detector.describe.return_value = {}
        with tempfile.TemporaryDirectory() as folder:
            config = replace(
                LiveTurretConfig(), output_root=folder, geometry=GeometrySettings(measured=True)
            )
            with (
                patch("laser_turret.turret.app.load_live_config", return_value=config),
                patch("laser_turret.turret.app.validate_hardware_ready"),
                patch("laser_turret.turret.app.load_policy_bundle", return_value=self.bundle),
                patch("laser_turret.yolo_world.UltralyticsYoloWorld", return_value=detector),
                patch("laser_turret.turret.app.open_camera", return_value=camera),
                patch(
                    "laser_turret.turret.motion.SupervisedJoints",
                    side_effect=ServoFault("setup failed"),
                ),
                self.assertRaises(ServoFault),
            ):
                main(
                    [
                        "--mode",
                        "motors",
                        "--servo-port",
                        "TEST_NOT_A_DEVICE",
                        "--targets",
                        "apple",
                    ]
                )
        camera.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
