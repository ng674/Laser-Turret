# Current project context — 2026-12-22

## Project and authors

Rutgers **CS 520: Principles of AI** final project by **Nikil Gokul (ng674)**
and **Andy Chen (ac2155)**. The main deliverable is the supervised held-apple
perception-to-action demonstration documented in the [final report](report/CS520_Final_Report.pdf).
The integration and report snapshot `f061350` was pushed to both `main` and
`nikil-dev`. Earlier statements that main was preserved or hardware remained
entirely disabled describe historical stages, not the final submitted state.

## Implemented demonstration

- Fixed C920, named capture, 640 × 360 at a requested 30 fps.
- Pretrained YOLO-World apple detections; approximate target body width 75 mm.
- Accepted 28-view intrinsic calibration and a two-depth effective pointing fit.
- Pan ID 2, home 1869, bounds 1414–2324; tilt ID 1, home 1712, bounds 1428–1996.
  Positive directions were observed as right/up.
- Independent bounded motor worker with serial feedback and 300 ms command lease.
- A supervised CART WAIT/FIRE imitation tree. The actual fitted splits use
  wobble ratio and aligned dwell; inference is deterministic.
- A separately armed Pico/Pololu output path, up to two seconds per demo attempt,
  with a 250 ms heartbeat and unchanged device/fault cutoffs.
- Repeat workflow: move, pause, align, activate, OFF, then relocate by at least
  three degrees for another attempt. The final script is not a continuous
  fast-target pursuit/interception policy.

Primary entry point: `scripts/Learned Apple Demo.command` using
`config/camera/physical_demo.toml` and `config/models/handheld_wait_fire.json`.
Explicit ports and calibration are rig-specific. This document does not authorize
operating hardware in a new session; default software modes remain dry.

## Evidence and limitations

The tree matched its teacher on 83,581 held-out synthetic decisions (300 episodes),
with 512 estimated starts and 313 estimated full two-second completions. These
are not physical hit rates. The original handheld learned run ended three
attempts early under movement/perception cutoffs. Following the two-depth repair,
two independent apple positions passed central-region optical checks and a
learned-mode confirmation completed the requested two seconds. See
[pointing repair evidence](verification/pointing_repair_20261222.json) and
[the learned-model record](LEARNED_WAIT_FIRE.md).

The pointing transform is an effective fit using approximate box dimensions,
not an independently surveyed physical pose or full-volume certification.
Thermal telemetry spikes and supply-boundary readings remain unresolved; a later
extended session stopped at a reported pan temperature of 54 C. Preserve the
50 C cutoff and all existing voltage, travel, stale-input, lease, and heartbeat
checks. The handheld demo has no independent hand/person veto or optical sensor.

## Separate research paths

The repository also retains CSRT/Kalman tracking, drift-classification tools,
offline perception, PID and Q-learning baselines, analytical/MuJoCo models, and
PPO tracking/firing experiments. PPO results are simulated, and PPO is not the
policy behind the final physical apple demonstration. Generic live fire mode is
a separate gated experimental path; its existence does not establish physical
PPO transfer. Use [LIVE_TURRET.md](LIVE_TURRET.md) for that runtime and
[SKEET_PPO.md](SKEET_PPO.md) for simulation.

## Working conventions

Keep perception, geometric conversion, decisions, motors, and optical interfaces
separate and testable. Preserve coordinate/timestamp contracts in
[INTERFACES.md](INTERFACES.md). Do not assume simulator parameters are measured
physical values. Split evaluation by whole episodes or sessions, keep raw runs
and detector caches out of Git, and record configuration, seeds, hashes, and
whether evidence is simulated, emulated, or physical. Historical stages remain
available in Git history and the dated integration documents.
