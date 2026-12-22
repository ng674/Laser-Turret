"""Normally-off GP0 controller, independent of vision and servo software.

Pin state is command/readback, not a measurement of the external switch output.
The Pololu slide switch must remain OFF for this control path to work.
"""

VERSION = "pico-cutoff-1"
HEARTBEAT_MS = 250
MAX_PULSE_MS = 100
MAX_MANUAL_ON_MS = 5000
COOLDOWN_MS = 100


class Controller:
    def __init__(self, pin, ticks_ms, ticks_diff):
        self.pin = pin
        self.now = ticks_ms
        self.diff = ticks_diff
        self.armed = False
        self.manual_session = False
        self.heartbeat = None
        self.pulse_start = None
        self.pulse_ms = 0
        self.last_off = None
        self.reason = "boot"
        self.pin.value(0)

    def stop(self, reason="off"):
        if self.pulse_start is not None:
            self.last_off = self.now()
        self.pin.value(0)
        self.pulse_start = None
        self.pulse_ms = 0
        self.armed = False
        self.manual_session = False
        self.heartbeat = None
        self.reason = reason

    def step(self):
        now = self.now()
        if self.armed and self.diff(now, self.heartbeat) >= HEARTBEAT_MS:
            self.stop("heartbeat_timeout")
        elif self.pulse_start is not None and self.diff(now, self.pulse_start) >= self.pulse_ms:
            if self.manual_session:
                self.stop("manual_complete")
            else:
                self.pin.value(0)
                self.pulse_start = None
                self.pulse_ms = 0
                self.last_off = now
                self.reason = "pulse_complete"

    def status(self):
        return dict(
            version=VERSION,
            armed=self.armed,
            gp0=self.pin.value(),
            reason=self.reason,
            heartbeat_ms=HEARTBEAT_MS,
            max_pulse_ms=MAX_PULSE_MS,
            max_manual_on_ms=MAX_MANUAL_ON_MS,
            manual_session=self.manual_session,
        )

    def command(self, line):
        self.step()
        parts = line.split()
        if parts == ["STATUS"]:
            return dict(ok=True, **self.status())
        if parts in (["OFF"], ["DISARM"]):
            self.stop("host_off")
        elif parts in (["ARM"], ["ARM_MANUAL"]):
            self.stop("armed_off")
            self.armed = True
            self.manual_session = parts == ["ARM_MANUAL"]
            self.heartbeat = self.now()
        elif parts == ["HB"] and self.armed:
            self.heartbeat = self.now()
        elif len(parts) == 2 and parts[0] == "MANUAL_ON" and parts[1].isdigit():
            duration = int(parts[1])
            now = self.now()
            if (
                not self.armed
                or not self.manual_session
                or not 1 <= duration <= MAX_MANUAL_ON_MS
                or self.pulse_start is not None
                or (self.last_off is not None and self.diff(now, self.last_off) < COOLDOWN_MS)
            ):
                self.stop("manual_rejected")
                return dict(ok=False, **self.status())
            self.pulse_start = now
            self.pulse_ms = duration
            self.reason = "manual_on"
            self.pin.value(1)
        elif len(parts) == 2 and parts[0] == "PULSE" and parts[1].isdigit():
            duration = int(parts[1])
            if not self.armed or not 1 <= duration <= MAX_PULSE_MS:
                self.stop("pulse_rejected")
                return dict(ok=False, **self.status())
            now = self.now()
            if self.pulse_start is not None or (
                self.last_off is not None and self.diff(now, self.last_off) < COOLDOWN_MS
            ):
                self.stop("pulse_rejected")
                return dict(ok=False, **self.status())
            self.pulse_start = now
            self.pulse_ms = duration
            self.reason = "pulse"
            self.pin.value(1)
        else:
            self.stop("invalid_command")
            return dict(ok=False, **self.status())
        return dict(ok=True, **self.status())


def main():
    from machine import WDT, WDT_RESET, Pin, reset_cause

    # Set LOW before importing/initializing the communication loop.
    pin = Pin(0, Pin.OUT, value=0)
    import json
    import select
    import sys
    import time

    controller = Controller(pin, time.ticks_ms, time.ticks_diff)
    poll = select.poll()
    poll.register(sys.stdin, select.POLLIN)
    watchdog = WDT(timeout=1000)
    line = ""
    discarding = False
    try:
        print(
            json.dumps(
                dict(ready=True, watchdog_reset=reset_cause() == WDT_RESET, **controller.status())
            )
        )
        while True:
            controller.step()
            events = poll.poll(1)
            if events:
                flags = events[0][1]
                if flags & (select.POLLERR | select.POLLHUP):
                    controller.stop("usb_error")
                    break
                if flags & select.POLLIN:
                    char = sys.stdin.read(1)
                    if not char:
                        controller.stop("usb_eof")
                        break
                    if char in "\r\n":
                        if line and not discarding:
                            print(json.dumps(controller.command(line)))
                        line = ""
                        discarding = False
                    elif discarding:
                        pass
                    elif not 32 <= ord(char) <= 126 or len(line) >= 64:
                        controller.stop("invalid_frame")
                        line = ""
                        discarding = True
                    else:
                        line += char
            controller.step()
            watchdog.feed()
    finally:
        controller.stop("loop_exit")
    # A stopped loop is not restarted/armed implicitly. The watchdog resets it.
    while True:
        time.sleep_ms(100)
