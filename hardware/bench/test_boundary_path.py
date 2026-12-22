import math
import unittest
from boundary_path import plan,at_time,closest_time

class PathTests(unittest.TestCase):
    def test_half_pace_preserves_geometry_and_reduces_acceleration(self):
        points,times,speeds=plan()
        slow,slowtimes,slowspeeds=plan(.5)
        self.assertEqual(points,slow)
        for a,b in zip(times,slowtimes): self.assertAlmostEqual(b,2*a)
        for a,b in zip(speeds,slowspeeds): self.assertAlmostEqual(b,.5*a)
        for i,(a,b) in enumerate(zip(slow,slow[1:])):
            acceleration=abs(slowspeeds[i+1]**2-slowspeeds[i]**2)/(2*math.dist(a,b))
            self.assertLessEqual(acceleration,5.00001)
    def test_unapproved_pace_rejected(self):
        for pace in [0,.1,1.1,float('nan')]:
            with self.assertRaises(ValueError): plan(pace)
    def test_recovery_uses_measured_position_without_jumping_ahead(self):
        points,times,_=plan()
        for t in [1,3,6,9]:
            t=min(t,times[-1]-.5)
            measured=at_time(points,times,t)
            recovered=closest_time(points,times,measured,t+.5)
            self.assertAlmostEqual(recovered,t,places=5)
            self.assertLessEqual(recovered,t+.5)
    def test_path_stays_inside_verified_rectangle(self):
        points,times,speeds=plan()
        self.assertEqual(points[0],points[-1])
        for x,y in points:
            self.assertLessEqual(abs(x),40.000001)
            self.assertLessEqual(abs(y),25.000001)
        self.assertEqual(speeds[0],0)
        self.assertEqual(speeds[-1],0)
        self.assertTrue(all(v>0 for v in speeds[1:-1]))
        self.assertTrue(all(a<b for a,b in zip(times,times[1:])))
    def test_acceleration_and_corner_speed_bounded(self):
        points,_,speeds=plan()
        for i,(a,b) in enumerate(zip(points,points[1:])):
            distance=math.dist(a,b)
            self.assertLessEqual(abs(speeds[i+1]**2-speeds[i]**2)/(2*distance),20.00001)
        for (x,y),v in zip(points,speeds):
            if abs(x)>36.00001 and abs(y)>21.00001:
                self.assertLessEqual(v*v/4,30.00001)
    def test_interpolation_never_exits_rectangle(self):
        points,times,_=plan()
        for i in range(2001):
            x,y=at_time(points,times,i*times[-1]/2000)
            self.assertLessEqual(abs(x),40.000001)
            self.assertLessEqual(abs(y),25.000001)
        self.assertEqual(at_time(points,times,9999),points[-1])

if __name__=='__main__': unittest.main()
