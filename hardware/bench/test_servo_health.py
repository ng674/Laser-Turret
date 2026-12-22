import unittest
from servo_health import confirm_cool, resume_checked, validated_temperature

class FakeBus:
    def __init__(self, temps, status=0, position=1712):
        self.temps=iter(temps); self.last=37; self.status=status; self.position=position; self.writes=[]
    def write(self,*args):
        self.writes.append(args)
    def read(self,sid,reg,size=1):
        if reg==63:
            self.last=next(self.temps,self.last); return self.last
        return {65:self.status,56:self.position,62:125,33:0,30:1,18:12}[reg]

class HealthTests(unittest.TestCase):
    def test_single_spike_is_confirmed_as_noise(self):
        b=FakeBus([52,37,38,37,37])
        self.assertEqual(validated_temperature(b,1),37)
    def test_confirmed_heat_remains_hot(self):
        b=FakeBus([52]*5)
        self.assertEqual(validated_temperature(b,1),52)
    def test_severe_sample_is_not_filtered_out(self):
        self.assertEqual(validated_temperature(FakeBus([70,37,37,37,37]),1),70)
        self.assertEqual(validated_temperature(FakeBus([52,37,70,37,37]),1),70)
    def test_recorded_spike_requires_five_cool_readings_before_resume(self):
        b=FakeBus([48,37,52,37,37,37,37,37])
        samples=confirm_cool(b,[1],[1712],[341],sleep=lambda _:None)
        self.assertEqual(len(samples),8)
        self.assertEqual(b.writes,[(1,40,[0])])
        resume_checked(b,[1],[1712],[341],[400],[1996])
        self.assertEqual(b.writes[-2][1:],(40,[1]))
        self.assertEqual(b.writes[-1][1],42)
    def test_persistent_overheat_stays_disabled(self):
        b=FakeBus([52]*30)
        with self.assertRaises(RuntimeError): confirm_cool(b,[1],[1712],[341],sleep=lambda _:None)
        self.assertEqual(b.writes,[(1,40,[0])])
    def test_temperature_near_cutoff_does_not_resume(self):
        b=FakeBus([49]*30)
        with self.assertRaises(RuntimeError): confirm_cool(b,[1],[1712],[341],sleep=lambda _:None)
        self.assertEqual(b.writes,[(1,40,[0])])
    def test_servo_fault_stays_disabled(self):
        b=FakeBus([37]*10,status=4)
        with self.assertRaises(RuntimeError): confirm_cool(b,[1],[1712],[341],sleep=lambda _:None)
        self.assertEqual(b.writes,[(1,40,[0])])
    def test_position_escape_stays_disabled(self):
        b=FakeBus([37]*10,position=2500)
        with self.assertRaises(RuntimeError): confirm_cool(b,[1],[1712],[341],sleep=lambda _:None)
        self.assertEqual(b.writes,[(1,40,[0])])

if __name__=='__main__': unittest.main()
