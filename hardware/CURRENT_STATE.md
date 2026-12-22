# Hardware status — 2026-12-22

This is the nikil-dev experiment. The user authorized merging the abhi-dev agent
with the current hardware work; main remains unchanged. See
[AGENT_INTEGRATION.md](../docs/AGENT_INTEGRATION.md) for verified results and limits.
Original integration had no devices connected. Subsequent user-authorized checks
found both servos and Pico, with pan 1864 / tilt 1715 encoder counts, stationary
and torque disabled. Pan reported 12.7 V / 26 C; tilt 12.5 V / 27 C, status zero.
Pico firmware handshake passed and final output was OFF/disarmed. With E15 OFF
(user confirmed), a real Pico 50 ms pulse command ended in GP0 LOW; a missing
heartbeat disarmed it. This is firmware GPIO readback, not an electrical or
optical measurement. Subsequent small motion tests are summarized below; no
learned optical activation has been performed.
C920 capture initially delivered only 9–10 fps at 1280x720 due to capture-mode
configuration fallback. The experimental profile now uses verified 640x360 /
30 fps NV12; a short full live-vision loop measured about 31.5 Hz. No apple was
detected during the ambient check; user-visible object testing is still needed.
Intrinsics must match 640x360. See docs/HARDWARE_TEST_PLAN.md for the next tests.

## Delivered configuration

| Label | Actual part / role | Current evidence |
| --- | --- | --- |
| E1 | Pololu #2810 Mini MOSFET slide switch, LV | Header strips soldered; manual and Pico-controlled LED tests passed. Physical slide switch stays OFF for GPIO control. |
| E2 | ALITOVE 12 V / 5 A supply | Servo-power branch only; existing bench protections retained. |
| E3 | 5 V / 4 A, 20 W supply | Separate switch branch; never parallel its positive rail with E2 or feed 12 V into Pico/optical module. |
| E4 / E5 | Two Waveshare ST3215-HS bus servos | Assembled and configured. Current logical mapping below supersedes early ID labels. |
| E6 | Original Raspberry Pi Pico, RP2040, headers fitted | MicroPython 1.29.0; switch-control firmware installed. Not the servo driver. |
| E7 | Wonrabai / Waveshare-compatible Bus Servo Adapter (A) | Computer-to-servo USB bus bridge. |
| Camera | Logitech C920 / C920S series, fixed mounting plan | Fixed webcam is assembled and has worked in earlier tracking tests. Current live availability and measured calibration still require checks. |
| E15 | Daier KCD2-201-B, four-terminal DPST rocker | User completed soldering, insulation and mounting; manual ON/OFF LED checks passed. No independent interlock qualification claimed. |
| E17 | VLM-650-01 LPO low-power laser module | Opened, leads extended and mounted; user observed earlier manual pulses. No optical activation during this integration. |

The user reports the assembly and wiring are now connected. Updated cable routing
and electrical readiness still need a current physical check before movement. Older bearings, shafts,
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

## New motion acceptance — 2026-12-22

User observed and confirmed positive pan toward the turret's right, positive tilt
upward, and loose cables throughout a combined rectangle. Config pan_sign and
tilt_sign remain +1; signs_verified is now true based on that observation.
Nominal individual sweeps were +/-10 degrees pan and +/-5 tilt; the combined
rectangle was +/-8 pan / +/-4 tilt. Actual sampled ranges were about -9.76..9.58
pan and -4.57..4.66 tilt. The repeat returned home and verified both torque states
OFF. This is direction/clearance acceptance, not calibrated pointing accuracy.

The initial smaller test stopped on one pan 73 C sample. Twenty post-stop
register checks were 34 C pan / 34-35 C tilt, status zero, both torques OFF.
A deliberate new preflight and larger repeat completed without another fault.
No cutoff was raised and no automatic fault rearm was introduced. The cause of
that thermal reading remains unresolved. See docs/verification/small_motion_checks.json.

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
separate from learned tracking/control. The original ML handoff prohibited Pico ARM/PULSE commands. The user has now
explicitly requested supervised learned firing; the new fire mode is separate,
calibration-gated and manually armed. Main is unchanged.

## Photo/CAD initialization — 2026-12-22

User supplied IMG_3434/3436/3437 with rulers and requested using them with CAD.
The profile now seeds camera position at [0.0375,-0.125,0.046] metres relative to
the common axis intersection. Nominal horn-relative sideways separation is about
15.3 cm, versus 12.5 cm from the common-axis origin; these are different references.
This is CAD-derived initialization supported by photo layout, not accepted camera
extrinsics. Yaw/pitch remain provisional, geometry.measured=false and boresight
unverified. No physical devices were opened during this review. See
[CAMERA_ALIGNMENT_SEED.md](../docs/CAMERA_ALIGNMENT_SEED.md). Actual angular/beam
alignment is still needed. User subsequently reported the apple body width as
about 7 cm plus 5 mm; the profile now uses 0.075 m as its approximate diameter.

## Remaining camera-to-system work

- Identify the actual camera/backend and log requested versus delivered mode/FPS.
- Accepted C920 intrinsics now exist at config/camera/c920_640x360_intrinsics.json:
  28 views, 21 mm squares, RMS 0.119 px, all implemented quality gates passed.
  The experimental profile now loads them; see docs/verification/camera_intrinsics_acceptance.json.
- Measure camera-to-axis transform, boresight, sign conventions and depth/parallax
  assumptions. A fixed offset camera cannot use pixels as joint angles directly.
- Reconcile simulation limits and dynamics with bench evidence, marking all other
  mass, friction, backlash, latency and geometry parameters provisional.
- The original Q-learning/PID approach remains available. The new PPO branch was
  evaluated against PID and recorded video; see the integration report.
- Motor mode rejects missing measured intrinsics/extrinsics and unverified signs.
  The new profile starts at ±10° pan / ±5° tilt, with explicit operator enable.
- Use laser-disconnected physical checks after accepted calibration. The user
  requested a separate fire mode: it requires measured calibration, verified
  beam alignment, explicit CLI opt-in and manual arming; normal modes stay dry.

## Provenance

Original bench workspace:
`/Users/nikilgokul/Documents/ChatGPT/Laser Turret/assembly_reference/`.
The small JSON summaries under `bench/evidence/` preserve historical absolute
trace paths; full raw JSONL traces and photos remain in that local workspace.
Paths in those reports are provenance and are not portable training fixtures.
No archived photos, recordings or large generated runs were copied into Git.
