import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import live_camera_servos as demo


class FakeBus:
    def __init__(self):
        self.writes = []
        self.closed = False

    def read(self, sid, address, size=1):
        return {40: 0, 33: 0, 30: 1, 18: 4, 9: 0, 11: 4095}[address]

    def feedback(self, sid):
        return {'position': {2: 1869, 1: 1712}[sid], 'voltage': 12.6,
                'temperature': 30, 'status': 0}

    def write(self, sid, address, data):
        self.writes.append((sid, address, data))

    def sync_write(self, address, values):
        self.writes.append(('sync', address, values))

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, stale=False):
        self.initial = True
        self.enabled = False
        self.sent = []
        self.stale = stale

    def poll(self, timeout=0):
        return self.initial or self.enabled

    def recv(self):
        if self.initial:
            self.initial = False
            return {'kind': 'target', 'frame': 1,
                    'captured': time.monotonic() - (1 if self.stale else 0),
                    'goal': [1869, 1712]}
        self.enabled = False
        return {'kind': 'stop'}

    def send(self, value):
        self.sent.append(value)
        if value['status'] == 'enabled':
            self.enabled = True

    def close(self):
        pass


class LiveDemoTests(unittest.TestCase):
    def test_partial_visibility_tracks_to_edge_without_using_slow_filtered_position(self):
        sample = SimpleNamespace(bbox=SimpleNamespace(x=-60, y=50, width=100, height=100),
                                 measured_x=-10, measured_y=100,
                                 filtered_x=500, filtered_y=500)
        goal = demo.observed_goal(sample, 1280, 720, [1869, 1712])
        self.assertEqual(goal, demo.screen_goal(0, 100, 1280, 720, [1869, 1712]))
        sample.bbox.x = -70
        with self.assertRaises(ValueError):
            demo.observed_goal(sample, 1280, 720, [1869, 1712])
        sample.bbox.x = -101
        with self.assertRaises(ValueError):
            demo.observed_goal(sample, 1280, 720, [1869, 1712])

    def test_current_measurement_is_used_and_invalid_measurements_fail_closed(self):
        sample = SimpleNamespace(bbox=SimpleNamespace(x=500, y=300, width=100, height=100),
                                 measured_x=550, measured_y=350, filtered_x=100, filtered_y=100)
        self.assertEqual(demo.observed_goal(sample, 1280, 720, [1869, 1712]),
                         demo.screen_goal(550, 350, 1280, 720, [1869, 1712]))
        sample.measured_x = float('nan')
        with self.assertRaises(ValueError):
            demo.observed_goal(sample, 1280, 720, [1869, 1712])

    def test_lost_enable_ack_requires_positive_readback_without_retrying_motion(self):
        bus = unittest.mock.Mock()
        bus.write.side_effect = TimeoutError('ACK missing')
        bus.read.return_value = 1
        self.assertTrue(demo.enable_checked(bus, 1))
        bus.write.assert_called_once_with(1, 40, [1])
        bus.read.assert_called_once_with(1, 40)
        bus.read.return_value = 0
        with self.assertRaises(TimeoutError):
            demo.enable_checked(bus, 1)
        bus.read.side_effect = TimeoutError('Still disconnected')
        with self.assertRaises(TimeoutError):
            demo.enable_checked(bus, 1)

    def run_worker_scenario(self, kinds, *, pause_delay=.02, fault_in_hold=False):
        """Exercise the actual worker with timed camera packets and a fake bus."""
        import servo_tracking_demo

        class ScriptedConnection(FakeConnection):
            def __init__(self):
                super().__init__()
                self.items = list(kinds)
                self.frame = 1
                self.ready_at = float('inf')
                self.in_hold = False

            def poll(self, timeout=0):
                return self.initial or bool(self.items and time.monotonic() >= self.ready_at)

            def recv(self):
                if self.initial:
                    return super().recv()
                kind = self.items.pop(0)
                if kind != 'pause':
                    self.frame += 1
                self.ready_at = time.monotonic() + (pause_delay if kind == 'pause' else .02)
                return {'kind': kind, 'frame': self.frame, 'captured': time.monotonic(),
                        'goal': [1969, 1762]}

            def send(self, value):
                self.sent.append(value)
                if value['status'] == 'enabled':
                    self.ready_at = time.monotonic() + .02
                if value['status'] == 'holding':
                    self.in_hold = True

        connection = ScriptedConnection()

        class ScenarioBus(FakeBus):
            def feedback(self, sid):
                value = super().feedback(sid)
                if fault_in_hold and connection.in_hold:
                    value['voltage'] = 12.8
                return value

        bus = ScenarioBus()
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(servo_tracking_demo, 'Bus', return_value=bus), \
             patch.object(demo.subprocess, 'run') as owner:
            owner.return_value.stdout = ''
            owner.return_value.returncode = 1
            log = Path(directory) / 'events.jsonl'
            demo.worker(connection, log)
            events = [json.loads(line) for line in log.read_text().splitlines()]
        return bus, connection, events

    def test_worker_holds_measured_position_then_resumes_after_return(self):
        bus, connection, events = self.run_worker_scenario(
            ['target', 'target', 'hold', 'hold', 'hold', 'target', 'target', 'stop'])
        names = [row['event'] for row in events]
        self.assertEqual(names.count('holding'), 1)
        self.assertEqual(names.count('resumed'), 1)
        hold_index = names.index('holding')
        resume_index = names.index('resumed')
        held_commands = [row for row in events[hold_index:resume_index]
                         if row['event'] == 'command']
        self.assertEqual(len(held_commands), 1)
        self.assertEqual(held_commands[0]['goals'], [1869, 1712])
        self.assertTrue(any(row['event'] == 'command' for row in events[resume_index:]))
        self.assertEqual([w for w in bus.writes if w[1] == 40][-2:],
                         [(2, 40, [0]), (1, 40, [0])])
        self.assertEqual(connection.sent[-1]['status'], 'stopped')

    def test_manual_reselection_pause_does_not_trip_normal_camera_watchdog(self):
        _, _, events = self.run_worker_scenario(
            ['target', 'pause', 'target', 'target', 'stop'], pause_delay=.45)
        names = [row['event'] for row in events]
        self.assertIn('holding', names)
        self.assertIn('resumed', names)
        self.assertIn('Stop requested', next(row['reason'] for row in events
                                             if row['event'] == 'stopped'))

    def test_camera_freeze_while_holding_still_disables_torque(self):
        bus, _, events = self.run_worker_scenario(['target', 'hold'])
        self.assertIn('holding', [row['event'] for row in events])
        self.assertIn('stale', next(row['reason'] for row in events
                                   if row['event'] == 'stopped'))
        self.assertEqual([w for w in bus.writes if w[1] == 40][-2:],
                         [(2, 40, [0]), (1, 40, [0])])

    def test_voltage_fault_during_hold_is_not_treated_as_recoverable_target_loss(self):
        _, _, events = self.run_worker_scenario(['hold'] * 20, fault_in_hold=True)
        names = [row['event'] for row in events]
        self.assertIn('holding', names)
        self.assertNotIn('resumed', names)
        self.assertIn('12.8 V', next(row['reason'] for row in events
                                   if row['event'] == 'stopped'))

    def test_pause_has_finite_deadline_and_normal_hold_needs_fresh_frames(self):
        pause = {'kind': 'pause', 'frame': 2, 'captured': 10.}
        self.assertEqual(demo.valid_message(pause, 11., 2), 2)
        with self.assertRaises(RuntimeError):
            demo.valid_message(pause, 41., 2)
        with self.assertRaises(RuntimeError):
            demo.valid_message(dict(pause, kind='hold'), 11., 1)

    def test_faster_profile_exceeds_old_cap_but_stays_inside_checked_speeds(self):
        current = [1869., 1712.]
        result = demo.smooth_step(current, [1983, 1769], .02)
        for old, new, speed in zip(current, result, demo.SPEED_LIMITS):
            velocity = (new - old) / demo.STEPS / .02
            self.assertGreater(velocity, 20)
            self.assertLessEqual(velocity, speed + 1e-9)

    def test_initial_roi_loss_allows_manual_reselection_before_any_motion(self):
        gate = demo.SelectionGate()
        def sample(state, latency=None, misses=0):
            return SimpleNamespace(state=state, processing_latency_ms=latency, misses=misses)
        self.assertEqual(gate.action(sample('initialized')), 'wait')
        self.assertEqual(gate.action(sample('lost', 15, 1)), 'wait')
        self.assertFalse(gate.submitted)
        self.assertEqual(gate.action(sample('reacquired', 15)), 'wait')
        self.assertEqual(gate.action(sample('tracking', 15)), 'wait')
        self.assertEqual(gate.action(sample('reacquired')), 'wait')
        for _ in range(2):
            self.assertEqual(gate.action(sample('tracking', 15)), 'wait')
        self.assertEqual(gate.action(sample('tracking', 15)), 'target')
        self.assertTrue(gate.submitted)
        self.assertEqual(gate.action(sample('lost', 15, 1)), 'hold')
        self.assertEqual(gate.action(sample('reacquired', 15)), 'hold')
        for _ in range(2):
            self.assertEqual(gate.action(sample('tracking', 15)), 'hold')
        self.assertEqual(gate.action(sample('tracking', 15)), 'target')

    def test_requested_voltage_boundary_is_exact_and_does_not_disable_other_guards(self):
        feedback = FakeBus().feedback(2)
        demo.check_health(2, feedback, (1414, 2324), 33)
        feedback['voltage'] = 12.7
        demo.check_health(2, feedback, (1414, 2324), 33)
        feedback['voltage'] = 12.8
        with self.assertRaisesRegex(RuntimeError, r'Servo 2: reported voltage 12\.8 V'):
            demo.check_health(2, feedback, (1414, 2324), 33)
        feedback['voltage'] = 9.9
        with self.assertRaisesRegex(RuntimeError, '9.9 V'):
            demo.check_health(2, feedback, (1414, 2324), 33)

    def test_other_health_limits_remain_independent(self):
        feedback = FakeBus().feedback(1)
        feedback['position'] = 2000
        feedback['status'] = 1
        with self.assertRaisesRegex(RuntimeError, 'position.*status fault.*temperature'):
            demo.check_health(1, feedback, (1428, 1996), 50)

    def test_corners_center_and_sign(self):
        self.assertEqual(demo.screen_goal(639.5, 359.5, 1280, 720, [1869, 1712]),
                         [1869, 1712])
        for x in (0, 1279):
            for y in (0, 719):
                pan, tilt = demo.screen_goal(x, y, 1280, 720, [1869, 1712])
                self.assertLessEqual(abs(pan - 1869), 114)
                self.assertLessEqual(abs(tilt - 1712), 57)
        self.assertLess(demo.screen_goal(1279, 0, 1280, 720, [1869, 1712], (-1, 1))[0], 1869)

    def test_invalid_coordinates_fail_closed(self):
        for x, y in ((math.nan, 5), (5, math.inf), (-1, 5), (1280, 5)):
            with self.assertRaises(ValueError):
                demo.screen_goal(x, y, 1280, 720, [1869, 1712])

    def test_slew_is_bounded_and_never_overshoots(self):
        p = [1869., 1712.]
        target = [1983, 1655]
        for _ in range(200):
            next_p = demo.smooth_step(p, target, .02)
            for old, new, goal, speed in zip(p, next_p, target, demo.SPEED_LIMITS):
                self.assertLessEqual(abs(new - old), speed * demo.STEPS * .02 + 1e-9)
                self.assertTrue(min(old, goal) <= new <= max(old, goal))
            p = next_p
        self.assertAlmostEqual(p[0], target[0], places=5)
        with self.assertRaises(RuntimeError):
            demo.smooth_step(p, target, .1)

    def test_stale_future_duplicate_lost_fail_closed(self):
        good = {'kind': 'target', 'captured': 10., 'frame': 2}
        self.assertEqual(demo.valid_message(good, 10.1, 1), 2)
        for message, now, last in ((good, 10.31, 1), (good, 9.9, 1),
                                   (good, 10.1, 2), ({'kind': 'stop'}, 10.1, 1)):
            with self.assertRaises(RuntimeError):
                demo.valid_message(message, now, last)

    def test_worker_stages_before_enable_and_disables_both_on_loss(self):
        import servo_tracking_demo
        bus = FakeBus()
        connection = FakeConnection()
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'events.jsonl'
            with patch.object(servo_tracking_demo, 'Bus', return_value=bus), \
                 patch.object(demo.subprocess, 'run') as owner:
                owner.return_value.stdout = ''
                owner.return_value.returncode = 1
                demo.worker(connection, log)
            events = [json.loads(line)['event'] for line in log.read_text().splitlines()]
        self.assertEqual([entry[1] for entry in bus.writes[:2]], [41, 41])
        self.assertEqual(bus.writes[2:4], [(2, 40, [1]), (1, 40, [1])])
        self.assertEqual([w for w in bus.writes if w[1] == 40][-2:],
                         [(2, 40, [0]), (1, 40, [0])])
        self.assertEqual(bus.writes[-1], (1, 41, [5]))
        self.assertIn('enabled', events)
        self.assertTrue(bus.closed)

    def test_stale_first_frame_never_opens_serial(self):
        import servo_tracking_demo
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(servo_tracking_demo, 'Bus') as bus:
            demo.worker(FakeConnection(stale=True), Path(directory) / 'events.jsonl')
            bus.assert_not_called()

    def test_camera_freeze_independently_disables_both_axes(self):
        import servo_tracking_demo

        class FrozenCamera(FakeConnection):
            def send(self, value):
                self.sent.append(value)

        bus = FakeBus()
        connection = FrozenCamera()
        began = time.monotonic()
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(servo_tracking_demo, 'Bus', return_value=bus), \
             patch.object(demo.subprocess, 'run') as owner:
            owner.return_value.stdout = ''
            owner.return_value.returncode = 1
            demo.worker(connection, Path(directory) / 'events.jsonl')
        self.assertLess(time.monotonic() - began, .7)
        self.assertIn('stale', connection.sent[-1]['reason'])
        self.assertTrue(any(entry[0] == 'sync' for entry in bus.writes))
        self.assertEqual([w for w in bus.writes if w[1] == 40][-2:],
                         [(2, 40, [0]), (1, 40, [0])])

    def test_startup_backlog_uses_fresh_latest_frame(self):
        now = time.monotonic()
        old = {'kind': 'target', 'frame': 1, 'captured': now - 1, 'goal': [1869, 1712]}
        queued = [dict(old, frame=2, captured=now - .8),
                  dict(old, frame=3, captured=now - .02)]
        connection = unittest.mock.Mock()
        connection.poll.side_effect = [True, True, False]
        connection.recv.side_effect = queued
        newest, frame = demo.latest_target(connection, old, 1)
        self.assertEqual(frame, 3)
        self.assertEqual(newest, queued[-1])

    def test_backlog_does_not_mask_lost_target_or_stale_latest(self):
        now = time.monotonic()
        old = {'kind': 'target', 'frame': 1, 'captured': now - 1, 'goal': [1869, 1712]}
        for queued in ([dict(old, frame=2, captured=now - .8)],
                       [{'kind': 'stop'}, dict(old, frame=3, captured=now - .02)],
                       [dict(old, frame=1, captured=now - .02)]):
            connection = unittest.mock.Mock()
            connection.poll.side_effect = [True] * len(queued) + [False]
            connection.recv.side_effect = queued
            with self.assertRaises(RuntimeError):
                demo.latest_target(connection, old, 1)


if __name__ == '__main__':
    unittest.main()
