import math
import unittest

from laser_turret.turret.motion import MotorLease


class MotorSmoothingTests(unittest.TestCase):
    def test_ramp_reversal_convergence_and_hold(self):
        lease = MotorLease(((-1, 1), (-1, 1)), 0.8, max_accel_rad_s2=6.0)
        lease.held = False
        lease.target = (0.3, -0.2)
        position = (0.0, 0.0)
        previous_velocity = lease.velocity
        for step in range(300):
            if step == 30:
                lease.target = (-0.3, 0.2)
            position = lease.step(position, 0.02)
            for velocity, before in zip(lease.velocity, previous_velocity):
                self.assertLessEqual(abs(velocity), 0.8 + 1e-9)
                # Arrival can cancel the remaining tiny velocity at the target.
                if abs(velocity) > 1e-9:
                    self.assertLessEqual(abs(velocity - before), 0.12 + 1e-9)
            self.assertTrue(all(math.isfinite(p) and -1 <= p <= 1 for p in position))
            previous_velocity = lease.velocity
        for actual, expected in zip(position, lease.target):
            self.assertAlmostEqual(actual, expected, places=8)
        lease.held = True
        self.assertEqual(lease.step(position, 0.02), position)
        self.assertEqual(lease.velocity, (0.0, 0.0))
