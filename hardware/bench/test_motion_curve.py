import math
import unittest
from motion_curve import Curve,scenario
from servo_tracking_demo import sync_packet,decode_feedback

class CurveTests(unittest.TestCase):
    def test_all_profiles_boundaries_and_finite_values(self):
        for profile in ['rectangle','pan_sine','tilt_sine','figure8']:
            p,t=scenario(profile,.8,.4,(-18,-10),1)
            c=Curve(p,t,'cubic')
            for i in range(2001):
                x,y=c.at(t[-1]*i/2000)
                self.assertTrue(math.isfinite(x) and math.isfinite(y))
                self.assertLessEqual(abs(x),40.000001)
                self.assertLessEqual(abs(y),25.000001)
    def test_cubic_has_continuous_velocity_and_no_node_overshoot(self):
        p,t=scenario('rectangle',.8,1,(0,0),1)
        c=Curve(p,t,'cubic')
        for i in range(1,len(t)-1):
            e=min(t[i]-t[i-1],t[i+1]-t[i])*1e-5
            a,b,d=c.at(t[i]-e),c.at(t[i]),c.at(t[i]+e)
            for axis in [0,1]: self.assertAlmostEqual((b[axis]-a[axis])/e,(d[axis]-b[axis])/e,delta=.02)
            for j in range(11):
                value=c.at(t[i-1]+(t[i]-t[i-1])*j/10)
                for axis in [0,1]:
                    self.assertGreaterEqual(value[axis],min(p[i-1][axis],p[i][axis])-1e-8)
                    self.assertLessEqual(value[axis],max(p[i-1][axis],p[i][axis])+1e-8)
    def test_bad_scenarios_rejected(self):
        for args in [('bad',.8,1,(0,0),1),('rectangle',.8,1,(0,0),2.3)]:
            with self.assertRaises(ValueError): scenario(*args)
    def test_sync_packet_matches_documented_layout(self):
        packet=sync_packet(42,{2:[1,2,0,0,238,2],1:[3,4,0,0,144,1]})
        self.assertEqual(packet[:7],bytes([255,255,254,18,131,42,6]))
        self.assertEqual(packet[7:14],bytes([2,1,2,0,0,238,2]))
        self.assertEqual(sum(packet[2:])&255,255)
        atomic=sync_packet(41,{2:[50,1,2,0,0,238,2],1:[50,3,4,0,0,144,1]})
        self.assertEqual(atomic[:7],bytes([255,255,254,20,131,41,7]))
        self.assertEqual(sum(atomic[2:])&255,255)
        with self.assertRaises(ValueError): sync_packet(42,{1:[1],2:[1,2]})
    def test_feedback_register_offsets(self):
        b=bytes([9,7,50,0,2,4,126,38,0,0,1,10,7,3,0])
        s=decode_feedback(b)
        self.assertEqual(s['position'],1801)
        self.assertEqual(s['voltage'],12.6)
        self.assertEqual(s['temperature'],38)
        self.assertEqual(s['moving'],1)
        self.assertEqual(s['target'],1802)

if __name__=='__main__': unittest.main()
