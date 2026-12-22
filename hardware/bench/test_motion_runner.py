"""End-to-end virtual-bus regression tests. Never opens a hardware port."""
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import boundary_test_1 as runner

CONFIG=json.loads(Path(__file__).with_name('servo_roles.json').read_text())

class Clock:
    t=0.0
    def now(self): return self.t
    def sleep(self,seconds): self.t+=max(0,seconds)

class VirtualBus:
    def __init__(self,clock,fault_after=None):
        self.clock=clock; self.last=clock.now(); self.fault_after=fault_after
        self.positions={CONFIG['pan_id']:float(CONFIG['pan_home_position']),CONFIG['tilt_id']:float(CONFIG['tilt_home_position'])}
        self.targets=self.positions.copy(); self.speeds={sid:750 for sid in self.positions}
        self.torque={sid:False for sid in self.positions}; self.closed=False
        self.writes=[]
    def update(self):
        dt=self.clock.now()-self.last; self.last=self.clock.now()
        for sid in self.positions:
            if self.torque[sid] and dt>0:
                desired=(self.targets[sid]-self.positions[sid])*(1-math.exp(-dt/.035))
                self.positions[sid]+=max(-self.speeds[sid]*dt,min(self.speeds[sid]*dt,desired))
    def read(self,sid,address,size=1):
        self.update()
        if address==65: return 4 if self.fault_after is not None and self.clock.now()>=self.fault_after else 0
        return {56:round(self.positions[sid]),63:31,62:125,33:0,30:1,18:12,
                9:0,11:4095,66:int(abs(self.positions[sid]-self.targets[sid])>4),40:int(self.torque[sid])}[address]
    def write(self,sid,address,data):
        self.writes.append((sid,address,list(data)))
        self.update()
        if address==40: self.torque[sid]=bool(data[0])
        elif address==41 and len(data)>1:
            target=int.from_bytes(bytes(data[1:3]),'little')
            axis='pan' if sid==CONFIG['pan_id'] else 'tilt'
            assert CONFIG['mechanically_checked_'+axis+'_min']<=target<=CONFIG['mechanically_checked_'+axis+'_max']
            self.targets[sid]=target
            self.speeds[sid]=int.from_bytes(bytes(data[5:7]),'little')
        elif address==42:
            target=int.from_bytes(bytes(data[:2]),'little')
            axis='pan' if sid==CONFIG['pan_id'] else 'tilt'
            assert CONFIG['mechanically_checked_'+axis+'_min']<=target<=CONFIG['mechanically_checked_'+axis+'_max']
            self.targets[sid]=target
            self.speeds[sid]=int.from_bytes(bytes(data[4:6]),'little')
    def sync_write(self,address,values):
        for sid,data in values.items(): self.write(sid,address,data)
    def feedback(self,sid):
        self.update()
        return dict(position=self.read(sid,56,2),temperature=31,status=self.read(sid,65),
                    voltage=12.5,moving=self.read(sid,66),sample_time=self.clock.now())
    def close(self): self.closed=True

class RunnerTests(unittest.TestCase):
    def test_excess_reference_dynamics_rejected_before_hardware(self):
        with patch.object(runner,'Bus',side_effect=AssertionError('Hardware must not open')):
            with self.assertRaises(ValueError):
                runner.run(pace=1,profile='figure8',scale=.4,multiplier=1.5,
                           interpolation='cubic',acceleration=10)
    def simulated_run(self,fault_after=None,**kwargs):
        clock=Clock(); bus=VirtualBus(clock,fault_after)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'servo_roles.json').write_text(json.dumps(CONFIG))
            (folder/'motion_model.json').write_text(Path(__file__).with_name('motion_model.json').read_text())
            with patch.object(runner,'__file__',str(folder/'runner.py')),patch.object(runner,'Bus',lambda:bus),\
                 patch.object(runner.time,'monotonic',clock.now),patch.object(runner.time,'sleep',clock.sleep),redirect_stdout(io.StringIO()):
                if fault_after is None:
                    runner.run(**kwargs)
                else:
                    with self.assertRaises(RuntimeError): runner.run(**kwargs)
            summary=json.loads((folder/'test_runs/latest_summary.json').read_text())
        self.assertTrue(bus.closed)
        return bus,summary
    def test_synchronized_offset_curve_returns_home(self):
        b,s=self.simulated_run(pace=.8,hz=50,synchronized=True,compact_feedback=True,
                              absolute_clock=True,interpolation='cubic',acceleration=20,
                              scale=.4,center_pan=-18,center_tilt=-10,label='simulation')
        self.assertTrue(s['passed'])
        self.assertEqual(s['temperature_pauses'],0)
        self.assertTrue(all(abs(p-h)<=12 for p,h in zip(s['final_feedback'],s['homes'])))
    def test_status_fault_disables_both_axes(self):
        b,s=self.simulated_run(fault_after=2,pace=.8,hz=50,synchronized=True,compact_feedback=True,
                              absolute_clock=True,interpolation='cubic',label='simulation_fault')
        self.assertFalse(s['passed'])
        self.assertFalse(any(b.torque.values()))
    def test_two_axis_figure8_simulation(self):
        _,s=self.simulated_run(profile='figure8',pace=.6,hz=50,synchronized=True,
                              compact_feedback=True,absolute_clock=True,interpolation='cubic',
                              acceleration=20,adaptive_preview=True,label='simulation_figure8')
        self.assertTrue(s['passed'])
    def test_streamed_goals_include_acceleration_atomically(self):
        b,s=self.simulated_run(profile='figure8',pace=1,multiplier=1.5,hz=50,synchronized=True,
                              compact_feedback=True,absolute_clock=True,interpolation='cubic',
                              acceleration=50,adaptive_preview=True,label='simulation_atomic')
        self.assertTrue(s['passed'])
        goals=[(address,data) for sid,address,data in b.writes if address in (41,42) and len(data)>1]
        self.assertTrue(goals)
        self.assertTrue(all(address==41 and len(data)==7 for address,data in goals))
        self.assertTrue(any(data[0]==50 for address,data in goals))

if __name__=='__main__': unittest.main()
