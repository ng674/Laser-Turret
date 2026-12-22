import unittest
from feedback_clock import FeedbackClock

class ClockTests(unittest.TestCase):
    def test_small_error_does_not_slow(self):
        c=FeedbackClock([1800,1700],0)
        self.assertEqual(c.update([1803,1703],[1800,1700],[1810,1710],.02,.02),1)
    def test_growing_error_slows_before_existing_fault_limit(self):
        c=FeedbackClock([1800,1700],0,4)
        for i in range(1,11): c.update([1800+i*4,1700],[1800+i*4+25,1700],[1850+i*4,1700],i*.02,.02)
        self.assertLess(c.rate,.5)
        self.assertGreaterEqual(c.rate,0)
    def test_actual_stall_still_raises(self):
        c=FeedbackClock([1800,1700],0)
        with self.assertRaises(RuntimeError): c.update([1800,1700],[1820,1700],[1830,1700],.8,.02)
    def test_large_reference_error_still_raises(self):
        c=FeedbackClock([1800,1700],0)
        c.update([1800,1700],[1900,1700],[1920,1700],.02,.02)
        with self.assertRaises(RuntimeError):c.update([1803,1700],[1900,1700],[1920,1700],.30,.02)
    def test_recovery_resets_clock_without_jump(self):
        c=FeedbackClock([1800,1700],0)
        c.reset([1810,1710],1)
        self.assertEqual(c.rate,0)
        self.assertLessEqual(c.update([1810,1710],[1810,1710],[1815,1715],1.02,.02),.01)

if __name__=='__main__':unittest.main()
