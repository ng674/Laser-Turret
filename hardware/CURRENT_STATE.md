# Hardware status and ownership — 2026-12-21

The user continues wiring/soldering in the original hardware chat. The separate
Q-learning/webcam chat owns software, simulation, replay and camera diagnostics.
It must not open servo/Pico serial ports, flash firmware, move motors, or change
wiring. Do not assume a camera working on the computer means it is mounted or
calibrated to the pan/tilt assembly. No new physical tests were run for this sync.

## Delivered configuration

| Label | Actual part / role | Current evidence |
| --- | --- | --- |
| E1 | Pololu #2810 Mini MOSFET slide switch, LV | Header strips soldered; manual and Pico-controlled LED tests passed. Physical slide switch stays OFF for GPIO control. |
| E2 | ALITOVE 12 V / 5 A supply | Servo-power branch only; existing bench protections retained. |
| E3 | 5 V / 4 A, 20 W supply | Separate switch branch; never parallel its positive rail with E2 or feed 12 V into Pico/optical module. |
| E4 / E5 | Two Waveshare ST3215-HS bus servos | Assembled and configured. Current logical mapping below supersedes early ID labels. |
| E6 | Original Raspberry Pi Pico, RP2040, headers fitted | MicroPython 1.29.0; switch-control firmware installed. Not the servo driver. |
| E7 | Wonrabai / Waveshare-compatible Bus Servo Adapter (A) | Computer-to-servo USB bus bridge. |
| Camera | Logitech C920 / C920S series, fixed mounting plan | User reports working webcam; discovery, capture mode, mounting and calibration require current checks. |
| E15 | Daier KCD2-201-B, four-terminal DPST rocker | Wires being soldered and insulated; manual cutoff is NOT yet installed/qualified. |
| E17 | VLM-650-01 LPO low-power laser module | Still boxed, disconnected. No optical activation in the software task. |

The printed assembly is largely assembled. The switch cradle/manual-switch branch
and final electronics wiring are still being completed. Older bearings, shafts,
DFRobot servo and analog-feedback descriptions in procurement files are historical.

## Current servo roles and checked range

Source of truth: `bench/servo_roles.json`. Encoder period is 4096 steps/revolution.

| Axis | Bus ID | Custom home command | Mechanically checked encoder bounds |
| --- | --- | --- | --- |
| Pan | 2 | 1869 | 1414–2324, approximately ±40 degrees about home |
| Tilt | 1 | 1712 | 1428–1996, approximately ±25 degrees about home |

The bounds were checked with the then-current cable routing; reassess after
routing changes. Degree signs in the simulator must be calibrated to actual
joint direction rather than inferred from screenshots or clockwise wording.

Latest recorded saved fastest rounded-rectangle preset completed its perimeter
in 6.485 s, returned home, and reported 0.527 degree maximum encoder/reference
error on each axis. Latest figure-eight completed in about 6.8 s and returned
home. Neither is an optical accuracy claim, a servo rated maximum, or a validated
ball-tracking speed. Thermal telemetry spikes remain unresolved. Existing voltage,
temperature, following-error, travel and timeout guards must remain in force.

The final-command governor may retime requests, so compare actual governed speed
and duration rather than preset names. The timing fit in `bench/motion_model.json`
is empirical servo compensation, not a learned visual-tracking policy.

## Pico branch

Source and evidence: `pico_control/`. GP0 drives E1 ON; ground is shared. It starts
OFF/disarmed, requires heartbeat within 250 ms, and caps individual pulses at
100 ms. USB ASCII command protocol: STATUS, ARM, HB, PULSE n, OFF/DISARM.
It is now an auto-start application; old Python-REPL blink commands are obsolete.
User observed three E1 LED pulses and OFF, OFF during Pico USB loss, and OFF after
USB reconnect. Readback is GPIO state, not independent voltage sensing. The 1 s
hardware watchdog is configured but its reset path was not fault-injection tested.

E1's physical ON position overrides GPIO. This software is not an independent
emergency stop and no interlock qualification is claimed. Keep source permission
separate from learned tracking/control. The current ML task must not transmit any
Pico ARM/PULSE commands.

## Remaining camera-to-system work

- Identify the actual camera/backend and log requested versus delivered mode/FPS.
- Save accepted intrinsics at the capture resolution; none is currently checked in.
- Measure camera-to-axis transform, boresight, sign conventions and depth/parallax
  assumptions. A fixed offset camera cannot use pixels as joint angles directly.
- Reconcile simulation limits and dynamics with bench evidence, marking all other
  mass, friction, backlash, latency and geometry parameters provisional.
- Train/evaluate Q-learning in simulation and recorded replay, with PID comparison.
- Physical camera-to-motor tracking is a later, separately authorized milestone
  after calibration and manual-stop/assembly readiness. No such run is authorized
  by the software handoff prompt.

## Provenance

Original bench workspace:
`/Users/nikilgokul/Documents/ChatGPT/Laser Turret/assembly_reference/`.
The small JSON summaries under `bench/evidence/` preserve historical absolute
trace paths; full raw JSONL traces and photos remain in that local workspace.
Paths in those reports are provenance and are not portable training fixtures.
No archived photos, recordings or large generated runs were copied into Git.
