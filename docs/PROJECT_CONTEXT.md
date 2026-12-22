# Project context

## Mission

Build a two-axis camera-based object-tracking research platform in small,
testable increments. Begin with offline perception and state estimation, then add
a CAD-derived MuJoCo digital twin, then hardware-in-the-loop motion. Treat any
optical source as a separate, normally-off subsystem. Use an LED or screen
reticle for all development and calibration.

## Operator-armed extension — 2026-12-22

After the integration snapshot was pushed to nikil-dev, the user explicitly
requested connecting learned firing to the existing Class 1 module. The new
fire mode requires explicit CLI opt-in, manual arming, accepted camera/sign/beam
alignment, bounded pulses and OFF on loss/faults. This supersedes the earlier
simulation-only task scope for this supervised experiment. Vision and motors
modes remain dry; main is unchanged. See docs/LIVE_TURRET.md and
HARDWARE_TEST_PLAN.md for actual connected-device results and remaining gates.
The verified experimental capture mode is now 640x360 / 30 fps. A 28-view
measured intrinsic calibration has now passed every quality gate (RMS 0.119 px)
and is loaded in config/live_turret.toml. Measured camera-to-axis extrinsics and
beam alignment remain missing. No learned physical optical test has been performed yet.

## Experimental integration — 2026-12-22

On nikil-dev, abhi-dev's trained PPO tracker and simulated firing agent coexist
with the existing main approach. See [AGENT_INTEGRATION.md](AGENT_INTEGRATION.md)
for current requirements, results and remaining calibration gates. The user now
reports the wiring and mounted optical module connected. No physical ports were
available during this integration; no new actuation was performed. New learned
runtime optical output is disconnected. The following December 21 snapshot is
historical and superseded where hardware/CURRENT_STATE.md differs.

## Current state — updated 2026-12-21

- Mechanical source of truth: `../cad/turret_v8_K1Max/cad/main.scad`.
- Nominal printed assembly: 14 pieces in two K1 Max print batches.
- Camera location in the OpenSCAD model is offset from the pan/tilt axes; do not
  assume camera pixels map directly to joint angles.
- The CAD and servo/horn interfaces are provisional pending physical measurement.
- Procurement planning recommends a laser-free motion/vision milestone first.
- Live C920 tracking, calibration tools, PID/fake-plant and MuJoCo integration,
  and the educational tabular Q-learning implementation are now on `main`.
- The user reports the webcam is running. No accepted measured intrinsics file
  or camera-to-axis extrinsic calibration is checked in. The provisional-FOV
  option is for simulation preview only, never physical aiming calibration.
- Standalone bench tests have exercised two Waveshare ST3215-HS servos. Their
  IDs, custom homes, checked cable/travel envelope, timing model and offline
  regression tests are in `hardware/bench/`. These bench successes do not qualify
  a live camera-to-hardware tracking loop or a maximum rated speed.
- The original RP2040 Pico runs the installed normally-off switch-control firmware
  in `hardware/pico_control/`. Its 250 ms heartbeat timeout, 100 ms pulse cap,
  boot-OFF behavior, user-observed LED pulses and USB-loss/reconnect checks passed.
- E15 manual-switch wiring/soldering remains in progress in the separate wiring
  chat. Its solder joints/insulation and installation are not signed off. E17 is
  still boxed and disconnected; do not activate or integrate it in this task.
- Current integration and next-agent instructions: `docs/QLEARNING_WEBCAM_HANDOFF.txt`.
  Current hardware notes supersede old procurement assumptions: `hardware/CURRENT_STATE.md`.

## Architecture rule

Keep these layers independent and testable:

```text
recorded/live frames -> detector -> tracker -> target selector -> desired bearing
                                            -> logger/evaluator

desired bearing -> simulated plant OR disabled hardware adapter -> telemetry
```

The perception layer must never write servo PWM/serial commands. A controller may
only consume a typed desired-bearing message after the simulator and hardware
safety gates pass.

## Safety constraints

- Default operating mode is `SIMULATION` or `VISION_ONLY`.
- No face/person class is eligible for target selection.
- Do not implement autonomous optical-source activation.
- Use a visible on-screen reticle or low-power LED dummy for alignment work.
- Hardware motion requires joint limits, rate limits, loss-of-track timeout,
  manual enable, independent stop, and a stable clamped base.
- A lost, stale, low-confidence, or out-of-bounds target means `HOLD`, never
  continued prediction-driven motion.
- Keep power actuation and perception in separate processes/interfaces.

## Engineering conventions

- Python 3.11+; type annotations on public functions.
- Keep the core tracking math independent of OpenCV, PyTorch, and MuJoCo.
- Every experiment records configuration, input identity, metrics, and seed.
- Train/validation/test data must be split by recording session, not random frame,
  to prevent near-duplicate leakage.
- Prefer recorded data and replayable tests before live camera work.
- New features need a unit test or a recorded replay acceptance test.
- Do not silently replace the mechanical source of truth or guessed dimensions.

## Current two-person milestone

- Person A owns recorded-video perception and tracking evaluation.
- Person B owns the MuJoCo-independent simulation plant and controller baseline,
  followed by the CAD-derived MuJoCo model.
- Both implement against `docs/INTERFACES.md` and avoid editing shared contracts
  without coordinating the change first.

`main` is the synchronized starting point as of this update. The new task explicitly
authorizes camera/controller integration across the original track boundary.
Use a `codex/` feature branch from current `main` and preserve the wiring chat's
exclusive ownership of physical assembly and device operations.

