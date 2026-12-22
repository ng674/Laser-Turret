import json
from pathlib import Path
import unittest
from motion_curve import scenario,Curve
from motion_model import TimingModel
from motion_governor import govern,command_dynamics,commanded_point

MODEL=TimingModel(json.loads(Path(__file__).with_name('motion_model.json').read_text()),[2,1],[1869,1712])

class GovernorTests(unittest.TestCase):
    def test_exact_failed_case_is_retimed_and_final_commands_fit(self):
        p,t=scenario('figure8',1,1,(0,0),2)
        old=command_dynamics(Curve(p,t,'cubic'),MODEL,50,[.15,.15],50)
        self.assertGreater(old['peak_acceleration_degrees_per_second_squared'][1],435)
        c,g=govern(p,t,'cubic',MODEL,50,[.15,.15],50,[1500,800])
        self.assertGreater(g['time_dilation'],1)
        self.assertLessEqual(g['time_dilation'],2)
        self.assertEqual(c.points,p)
        self.assertLessEqual(max(g['command_dynamics']['peak_acceleration_degrees_per_second_squared']),g['acceleration_limit']*1.000001)
        for v,limit in zip(g['command_dynamics']['peak_velocity_degrees_per_second'],g['velocity_limits']):
            self.assertLessEqual(v,limit*1.000001)
        for i in range(1001):
            target,_=commanded_point(c,MODEL,50,[.15,.15],i*c.times[-1]/1000)
            self.assertLessEqual(abs(target[0]),25.00001)
            self.assertLessEqual(abs(target[1]),12.00001)
    def test_already_feasible_path_keeps_timing(self):
        p,t=scenario('rectangle',.5,1,(0,0),1)
        _,g=govern(p,t,'cubic',MODEL,20,[.15,.15],50,[375,200])
        self.assertEqual(g['time_dilation'],1)
    def test_unfeasible_request_rejected(self):
        p,t=scenario('figure8',1,.4,(0,0),2.25)
        with self.assertRaises(ValueError):govern(p,t,'cubic',MODEL,10,[.15,.15],50,[1500,800])

if __name__=='__main__':unittest.main()
