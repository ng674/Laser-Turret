import json
from pathlib import Path
import unittest
from boundary_test_1_tuned import preset_settings
from motion_curve import Curve,scenario,dynamics
from motion_model import TimingModel
from motion_governor import govern

class PresetTests(unittest.TestCase):
    def test_all_saved_presets_stay_inside_bounds_and_dynamics(self):
        c=json.loads(Path(__file__).with_name('servo_roles.json').read_text())
        homes=[c['pan_home_position'],c['tilt_home_position']]
        bounds=[(c['mechanically_checked_pan_min'],c['mechanically_checked_pan_max']),
                (c['mechanically_checked_tilt_min'],c['mechanically_checked_tilt_max'])]
        model=TimingModel(json.loads(Path(__file__).with_name('motion_model.json').read_text()),[c['pan_id'],c['tilt_id']],homes)
        for name in ['precision','fast','fastest_checked','figure8_checked']:
            s=preset_settings(name)
            self.assertEqual(s['hz'],50)
            self.assertTrue(s['synchronized'] and s['adaptive_preview'])
            p,t=scenario(s.get('profile','rectangle'),s['pace'],1,(0,0),s['multiplier'])
            speeds=[round(cap*s['pace']*s['multiplier']) for cap in [750,400]]
            curve,g=govern(p,t,s['interpolation'],model,s['acceleration'],[.15,.15],s['hz'],speeds)
            t=curve.times;d=dynamics(curve)
            self.assertLessEqual(max(g['command_dynamics']['peak_acceleration_degrees_per_second_squared']),g['acceleration_limit']*1.000001)
            for i in range(1001):
                point=curve.at(t[-1]*i/1000)
                for h,x,(lo,hi) in zip(homes,point,bounds):
                    self.assertTrue(lo<=h+round(x*4096/360)<=hi)
            for v,cap in zip(d['peak_velocity_degrees_per_second'],[750,400]):
                self.assertLessEqual(v,round(cap*s['pace']*s['multiplier'])*360/4096*.9)
            self.assertLessEqual(max(d['peak_acceleration_degrees_per_second_squared']),s['acceleration']*8.7*.9)
    def test_default_is_fast_and_unknown_preset_rejected(self):
        self.assertEqual(preset_settings()['label'],'tuned_fast')
        with self.assertRaises(ValueError):preset_settings('unbounded')

if __name__=='__main__':unittest.main()
