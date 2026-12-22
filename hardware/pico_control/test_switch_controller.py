import unittest
from switch_controller import Controller


class Pin:
    def __init__(self):
        self.level = 1

    def value(self, level=None):
        if level is not None:
            self.level = level
        return self.level


class CutoffTests(unittest.TestCase):
    def setUp(self):
        self.clock = 0
        self.pin = Pin()
        self.control = Controller(self.pin, lambda: self.clock,
                                  lambda a, b: ((a-b+512) % 1024)-512)

    def test_boot_and_unarmed_pulse_are_off(self):
        self.assertEqual(self.pin.value(), 0)
        self.assertFalse(self.control.command("PULSE 100")["ok"])
        self.assertEqual(self.pin.value(), 0)

    def test_pulse_ends_at_deadline(self):
        self.control.command("ARM")
        self.control.command("PULSE 100")
        self.clock = 99
        self.control.step()
        self.assertEqual(self.pin.value(), 1)
        self.clock = 100
        self.control.step()
        self.assertEqual(self.pin.value(), 0)

    def test_heartbeat_cuts_short_active_pulse(self):
        self.control.command("ARM")
        self.clock = 200
        self.control.command("PULSE 100")
        self.clock = 249
        self.control.step()
        self.assertEqual(self.pin.value(), 1)
        self.clock = 250
        self.control.step()
        self.assertEqual(self.pin.value(), 0)
        self.assertFalse(self.control.armed)
        self.assertEqual(self.control.reason, "heartbeat_timeout")

    def test_status_does_not_extend_heartbeat(self):
        self.control.command("ARM")
        self.clock = 200
        self.control.command("STATUS")
        self.clock = 250
        self.assertFalse(self.control.command("STATUS")["armed"])
        self.assertFalse(self.control.command("HB")["ok"])

    def test_heartbeat_maintains_session_without_turning_on(self):
        self.control.command("ARM")
        for self.clock in (200, 400, 600):
            self.assertTrue(self.control.command("HB")["armed"])
            self.assertEqual(self.pin.value(), 0)

    def test_bad_commands_and_excess_pulse_disarm(self):
        for bad in ("PULSE 101", "PULSE -1", "PULSE 0", "ON", "PULSE 1 extra", "HB extra"):
            self.control.command("ARM")
            self.assertFalse(self.control.command(bad)["ok"])
            self.assertFalse(self.control.armed)
            self.assertEqual(self.pin.value(), 0)

    def test_off_stops_active_output(self):
        self.control.command("ARM")
        self.control.command("PULSE 100")
        self.control.command("OFF")
        self.assertEqual(self.pin.value(), 0)
        self.assertFalse(self.control.armed)

    def test_pulse_cannot_be_extended_or_immediately_repeated(self):
        self.control.command("ARM")
        self.control.command("PULSE 100")
        self.clock = 50
        self.assertFalse(self.control.command("PULSE 100")["ok"])
        self.control.command("ARM")
        self.assertFalse(self.control.command("PULSE 100")["ok"])
        self.clock = 150
        self.control.command("ARM")
        self.assertTrue(self.control.command("PULSE 100")["ok"])

    def test_timeout_and_pulse_across_ticks_wrap(self):
        self.clock = 950
        self.control.command("ARM")
        self.clock = 126  # 200 ms later, across wrap
        self.control.command("PULSE 100")
        self.clock = 176
        self.control.step()
        self.assertEqual(self.pin.value(), 0)
        self.assertFalse(self.control.armed)


if __name__ == "__main__":
    unittest.main()
