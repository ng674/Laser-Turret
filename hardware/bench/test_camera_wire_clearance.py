import json
import unittest

import camera_wire_clearance_test as wire
import live_camera_servos as bridge


class ClearanceTests(unittest.TestCase):
    def test_missing_webcam_does_not_fall_back_to_facetime(self):
        with self.assertRaisesRegex(RuntimeError, 'C920 video device missing'):
            wire.require_webcam({'SPCameraDataType': [{'_name': 'FaceTime HD Camera'}]})
        wire.require_webcam({'SPCameraDataType': [{'_name': 'HD Pro Webcam C920'},
                                                {'_name': 'FaceTime HD Camera'}]})

    def test_entire_path_stays_in_small_range_and_returns_home(self):
        homes = [1869, 1712]
        previous = homes
        for i in range(1201):
            goal = wire.rectangle_goal(i * .01, homes)
            for axis, (p, g, h, span) in enumerate(zip(previous, goal, homes, (10, 5))):
                self.assertLessEqual(abs(g - h), round(span * bridge.STEPS))
                if i:
                    self.assertLessEqual(abs(g - p), 3)
            previous = goal
        self.assertEqual(wire.rectangle_goal(wire.PATH_SECONDS, homes), homes)
        with self.assertRaises(ValueError):
            wire.rectangle_goal(-1, homes)

    def test_pulses_are_bounded_and_spaced_and_off_is_explicit(self):
        class Console:
            def __init__(self):
                self.commands = []

            def write(self, data):
                self.commands.append(data.decode().strip())

            def until(self, marker, timeout):
                cmd = self.commands[-1]
                r = {'version': 'pico-cutoff-1', 'ok': True, 'gp0': int(cmd == 'PULSE 100'),
                     'armed': cmd in ('ARM', 'HB', 'PULSE 100'), 'max_pulse_ms': 100,
                     'heartbeat_ms': 250}
                return (json.dumps(r) + '\n').encode()

        now = [0.]
        console = Console()
        pulses = wire.BoundedFlashes(console, lambda: now[0])
        pulses.off()
        self.assertTrue(pulses.tick())
        now[0] = .1
        self.assertFalse(pulses.tick())
        now[0] = .31
        self.assertTrue(pulses.tick())
        pulses.off()
        self.assertEqual(console.commands.count('PULSE 100'), 2)
        self.assertEqual(console.commands[-1], 'OFF')
        self.assertNotIn('PULSE 101', console.commands)

    def test_missing_off_confirmation_never_arms_or_pulses(self):
        class UnsafeConsole:
            def __init__(self):
                self.commands = []

            def write(self, data):
                self.commands.append(data.decode().strip())

            def until(self, marker, timeout):
                return (json.dumps({'version': 'pico-cutoff-1', 'ok': True, 'gp0': 1,
                                    'max_pulse_ms': 100, 'heartbeat_ms': 250}) + '\n').encode()

        console = UnsafeConsole()
        flashes = wire.BoundedFlashes(console)
        with self.assertRaises(RuntimeError):
            flashes.tick()
        self.assertEqual(console.commands, ['STATUS'])


if __name__ == '__main__':
    unittest.main()
