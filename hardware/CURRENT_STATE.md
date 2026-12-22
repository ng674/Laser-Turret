# Current hardware state — 2026-12-22

This is the assembled rig used by Nikil Gokul and Andy Chen for the **CS 520**
final project. The integrated code was synchronized to `main` and `nikil-dev` at
`f061350`. The [report](../docs/report/CS520_Final_Report.pdf) and
[pointing evidence](../docs/verification/pointing_repair_20261222.json) supersede
earlier no-device, boxed-laser, and calibration-pending snapshots.

## Delivered build

| Label | Component / role | Recorded state |
| --- | --- | --- |
| E1 | Pololu #2810 LV switch | Soldered; controlled by Pico GP0. Physical slide stays OFF for GPIO control. |
| E2 | 12 V / 5 A supply | Servo branch; reported-voltage allowance is 12.7 V in this rig's profile, not an independent voltage measurement or supply fix. |
| E3 | 5 V / 4 A supply | Separate optical/switch branch; do not combine its positive rail with the servo supply. |
| E4/E5 | Waveshare ST3215-HS servos | Mounted; serial feedback and movement checks completed. |
| E6 | Original RP2040 Pico | Headers fitted; `pico-cutoff-1` normally-OFF firmware installed. |
| E7 | Bus Servo Adapter A | USB bridge to the daisy-chained servo bus. |
| Camera | Fixed Logitech C920/C920S | Named C920 capture, accepted 640 × 360 calibration, requested 30 fps. |
| E15 | Four-terminal rocker cutoff | User completed soldering, insulation and mounting; manual checks recorded. |
| E17 | VLM-650-01 LPO Class 1 module | Mounted with extended leads; selected physical optical frames recorded. |

## Servo mapping and motion

Source: [servo_roles.json](bench/servo_roles.json). Encoder period: 4096 steps/rev.

| Axis | Bus ID | Home | Checked encoder bounds | Observed positive direction |
| --- | --- | --- | --- | --- |
| Pan | 2 | 1869 | 1414–2324 (about ±40°) | Right |
| Tilt | 1 | 1712 | 1428–1996 (about ±25°) | Up |

The bounds depend on the checked cable route; revisit after moving wires or mounts.
Bench rectangle and figure-eight runs are encoder/reference studies, not optical
accuracy or ball-tracking speed qualifications. The final apple script requests
400 steps/s (about 35.2°/s), independently of faster bench presets. The motor
worker retains its 300 ms lease and bounded acceleration/travel.

## Calibration and final supervised demo

- C920: 28 checkerboard views, 21 mm squares, 0.1187 px RMS reprojection error.
- Two-depth effective pointing fit: 18 fitting spots; 0.0724° RMS. Two withheld
  checks: 0.0354° and 0.0858°. The roughly 7 × 7 cm target face remains provisional.
- Two later apple positions passed repeated central-region spot checks.
- A learned WAIT/FIRE confirmation completed its requested two-second activation;
  the saved frame shows a spot on the apple and final Pico state OFF/disarmed.
- The earlier handheld learned run had three attempts ending early under motion
  or perception cutoffs. These are preserved in the evidence, not counted as full
  two-second completions.

The primary launcher is `scripts/Learned Apple Demo.command`, with
`config/camera/physical_demo.toml`. Explicit serial paths are machine-specific;
reconnecting devices may change them. The final demo uses geometric aiming and
a supervised-imitation tree, not PPO. Only local held-object behavior is established.

## Pico protocol and limits

GP0 controls E1 ON, with common ground. Boot and exit are OFF/disarmed. Normal
`PULSE n` is capped at 100 ms. Separately armed `ARM_MANUAL` / `MANUAL_ON n`
supports up to 5000 ms; the demo requests 2000 ms. Heartbeat loss after 250 ms,
explicit OFF, or the device deadline ends output. The host requests OFF on target
loss, stale input, misalignment, fault, or operator exit. GPIO readback is not an
independent optical-power measurement, and the watchdog reset path has not been
comprehensively fault-injection tested. E15 is the physical supply interruption;
E1's physical ON position overrides GPIO control.

## Unresolved issues and scope

Thermal spikes and 12.6–12.7 V supply-boundary telemetry need independent
instrumentation. A later extended session stopped at a reported pan temperature
of 54 C; later readings were 35–36 C. This does not establish either harmless
sensor error or sustained overheating. Preserve the 50 C cutoff and all existing
voltage/status/following-error/travel/timeout checks. Do not automatically rearm
a hardware fault. No hardware operation is performed merely by reading this file.

The supervised handheld mode has no independent hand/person veto or optical
sensor. It is not a certified safety system. Broad-volume hit rates, full camera
coverage, and tossed-object interception remain unverified. Historical integration
and procurement records should not override this current state.
