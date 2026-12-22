# Pico switch-control cutoff

Installed and verified on E6 (original RP2040 Pico), 2026-12-16. MicroPython
1.29.0 remains installed. `main.py` starts this application automatically; the
USB connection now accepts the command protocol below rather than Python REPL
expressions. Current observed port: `/dev/cu.usbmodem101`; recheck after reconnects.

## Current assembly and scope

- E1 Pololu #2810 headers soldered; manual LED and Pico-controlled LED tests passed
  after correcting the board alignment. Its **physical slide switch must stay OFF**.
- E1 six-pin side: breadboard rows 10–15. Five-pin side: rows 11–15.
- E3 is a separately powered 5 V / 4 A supply, connected through E16.
- E3 positive to J15 (VIN); E3 negative to J13 (GND).
- Pico occupies C30–C49 / H30–H49, USB toward row 30 and E1.
- Yellow A30 (Pico GP0) to J11 (E1 ON).
- Black A32 (Pico GND) to I13 (E1 GND).
- E17 laser remains unopened and disconnected. E3 was to remain unplugged during
  firmware installation and the pin-state tests. No camera, vision, servo, or
  autonomous optical-source activation is integrated with this firmware.

Always verify the actual placement if either board has moved. Breadboard
coordinates alone cannot identify a pin after a board shift.

## Behavior

Startup initializes GP0 LOW and disarmed. ARM alone leaves it LOW. An active
session needs HB at intervals shorter than 250 ms (target 100 ms). PULSE accepts
1–100 ms, cannot extend an ongoing pulse, and requires at least 100 ms off
between pulses. PULSE does not refresh the heartbeat. Heartbeat expiry sets
LOW and disarms. OFF/DISARM and invalid commands do the same. STATUS does not
refresh the heartbeat. A 1-second hardware watchdog is configured as a backup
for a stalled application loop; this reset behavior has not been fault-injection
tested on hardware. The running software loop checks deadlines every iteration,
normally about 1 ms, but this is not a hard-real-time timing guarantee.

The Pololu physical ON position overrides the GPIO control; this software cannot
cut off a board held ON manually. This module and software are not an independent
emergency disconnect. Do not describe the entire optical subsystem as safety
validated. A physical output-voltage/current measurement has not been performed.

## USB commands

ASCII lines, terminated by newline; one JSON response per complete nonempty line:

| Command | Action |
| --- | --- |
| `STATUS` | Report commanded GP0 state, arm state, and reason |
| `ARM` | Start a session while keeping GP0 LOW |
| `HB` | Renew an existing session without turning on GP0 |
| `PULSE 100` | Bounded 100 ms GP0 pulse, only while armed |
| `OFF` / `DISARM` | Immediately command LOW and disarm |

The application does not acknowledge incomplete lines; its deadlines continue
running during fragmented, malformed, or absent input. Overlong/non-ASCII frames
disarm and are discarded through newline. The status `gp0` is a software pin
readback, not independent feedback from the Pololu output.

Do not run the old `exec(...)` REPL blink scripts against the running application.
They are invalid protocol commands. Ctrl-C exits the application with GP0 LOW;
the already-started watchdog then resets the Pico. Future firmware maintenance
must account for this reset instead of assuming an unrestricted persistent REPL.
BOOTSEL firmware recovery remains available.

## Evidence

`installation_report.json` records verified on-device file SHA-256 values and
responses. Verified on the actual Pico with E3 unplugged:

- Automatic application start after soft reset: LOW and disarmed.
- PULSE rejected before ARM.
- 100 ms pulse returned LOW automatically.
- Pulse initiated about 190 ms after ARM was cut short by the 250 ms heartbeat
  deadline, rather than completing its requested 100 ms.
- Invalid command during a pulse caused LOW and disarmed.
- A 101 ms pulse was rejected.
- Repeated HB maintained an armed session without turning GP0 on.
- Final state LOW and disarmed.

Nine host-side unit tests also cover expiry boundaries, cooldown, heartbeat loss,
invalid commands, and tick-counter wraparound. The user confirmed three powered E1 LED flashes with this firmware, followed by
OFF. With E3 still powered and E1 physical switch OFF, the user also confirmed
E1 stayed OFF when Pico USB was unplugged and after it was reconnected. These
are visible LED observations, not independent output-voltage measurements.
No laser test was performed; E17 remains boxed. See powered_led_check.json.

Source: [MicroPython watchdog documentation](https://docs.micropython.org/en/latest/library/machine.WDT.html).


## E15 manual cutoff assembly update

E15 rocker leads were soldered and heat-shrink insulated, then connected through
two separate E8 WAGO connectors into the E16-positive-to-E1-VIN path. User
confirmed the manual E15 ON/OFF test with Pico USB disconnected, then confirmed
E1 LED pulses stopped immediately and stayed OFF when E15 was switched OFF
during an ongoing 40-pulse Pico test. Each pulse was capped at 100 ms and the
Pico ended OFF/disarmed. See manual_cutoff_pulse_test.json. This is a functional
LED check, not independent voltage measurement or full safety qualification.
E17 remains boxed/disconnected; final mounting and strain relief are pending.


## Five-second manual test extension — 2026-12-22

The user explicitly requested one continuous five-second illumination rather than
flashes. The prepared firmware adds `ARM_MANUAL` (still OFF), then `MANUAL_ON 5000`.
Normal `ARM` does not permit this command; `PULSE` remains limited to 100 ms.
The manual duration cannot be extended while active and automatically ends OFF
and disarmed. Heartbeats remain mandatory within 250 ms; OFF, invalid commands,
USB loss and watchdog behavior remain in force. The manual extension is separate
from learned firing and is not used by its runtime driver.

`scripts/manual_apple_aim.py --continuous-seconds 5` checks firmware capability
before enabling motors, aims with output OFF, and starts the explicit manual
interval only after fresh in-range alignment. During the interval it holds the
servos and checks apple detection, camera freshness, alignment and joint health.
It ends OFF immediately on failure; it cannot promise five seconds if the apple
moves away. No background heartbeat is used.

Host checks cover the five-second deadline, rejection from ordinary ARM,
non-extension, duration limits, heartbeat loss, explicit OFF and tick wraparound.
This extension is now installed on the Pico. With E15 OFF, GPIO readback stayed
HIGH until the five-second deadline (first LOW sampled at 5.018 s), then ended
OFF/disarmed. Ordinary ARM rejection, lost-heartbeat cutoff and explicit OFF
also passed on-device. This is commanded-pin evidence, not yet an observed
five-second optical test. See continuous_manual_verification_20261222.json.
Physically isolate laser power before firmware maintenance/reboot.
