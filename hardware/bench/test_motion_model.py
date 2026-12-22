import json
from pathlib import Path
import unittest
from motion_model import TimingModel

DATA=json.loads(Path(__file__).with_name('motion_model.json').read_text())

class ModelTests(unittest.TestCase):
    def test_preview_grows_with_speed_and_is_direction_symmetric(self):
        m=TimingModel(DATA,[2,1],[1869,1712])
        slow=m.previews([10,10],20); fast=m.previews([30,30],20)
        self.assertTrue(all(a<b for a,b in zip(slow,fast)))
        self.assertEqual(fast,m.previews([-30,-30],20))
    def test_prediction_is_bounded_and_drops_with_higher_ramp(self):
        m=TimingModel(DATA,[2,1],[1869,1712])
        self.assertEqual(m.previews([10000,10000],10),[.25,.25])
        self.assertTrue(all(a>b for a,b in zip(m.previews([30,30],10),m.previews([30,30],20))))
    def test_wrong_setup_or_nonfinite_input_rejected(self):
        with self.assertRaises(ValueError): TimingModel(DATA,[1,2],[1869,1712])
        with self.assertRaises(ValueError): TimingModel(DATA,[2,1],[1852,1712])
        with self.assertRaises(ValueError): TimingModel(DATA,[2,1],[1869,1712]).previews([float('nan'),0],20)

if __name__=='__main__': unittest.main()
