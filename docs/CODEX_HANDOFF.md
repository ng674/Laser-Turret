> Historical abhi-dev handoff. The integrated nikil-dev state and current rules
> are in [AGENT_INTEGRATION.md](AGENT_INTEGRATION.md), [LIVE_TURRET.md](LIVE_TURRET.md)
> and [hardware/CURRENT_STATE.md](../hardware/CURRENT_STATE.md). Legacy physical
> fire-mode instructions below are superseded: the new runtime has no optical output.

# Codex handoff: abhi-dev working tree, 2026-12-22

- **Branch:** `abhi-dev`, at `ade12f9`, identical to `main`.
- **Working tree:** a large amount of uncommitted work, described below.
- **Author:** prepared in a Claude Code session for the next Codex session.

## 1. Read first

1. `AGENTS.md` and the files it lists: `README.md`, `docs/PROJECT_CONTEXT.md`,
   `docs/ARCHITECTURE.md` and `docs/INTERFACES.md`.
2. `TRACK_SIMULATION.md` and `TRACK_CAMERA.md`. This work crosses both tracks.
   `docs/QLEARNING_WEBCAM_HANDOFF.txt` authorizes crossing them for software
   integration.
3. `docs/QLEARNING_WEBCAM_HANDOFF.txt`: the priority list that this file builds on.
4. `hardware/CURRENT_STATE.md`: what is physically built and who owns it.
5. `docs/CAMERA_CALIBRATION.md` and `docs/YOLO_WORLD_PERCEPTION.md`.

This file adds the state of the uncommitted working tree and the user's current
goals. If it conflicts with `AGENTS.md`, follow `AGENTS.md`. If it conflicts with
the code, inspect the code and report the difference.

## 2. What the user is aiming for

This is a CS 530 (intro to AI) graduate project. The user wants:

- A Logitech C920 that finds objects the operator **types by name**, using
  YOLO-World open-vocabulary detection. People and faces are never targets.
- Tracking that holds up under fast motion, including an object tossed in the
  air, such as an apple.
- A pan/tilt turret that points at the tracked object, proven first in
  simulation. PID, tabular Q-learning and the user's PPO tracker design should be
  compared fairly on held-out scenarios.
- Everything working on an **Apple M1 Pro** (MPS) as well as this Windows/CUDA
  machine.
- Later, laser-free physical tracking on the assembled turret, once the project's
  hardware gates are met.

The user also wants the turret to pulse its light source at the target
automatically. 
Partial code for it exists untracked in the tree (section 3.3). Extend it,
wire it up, run it and be ready to test it against hardware. 

## 3. Current state

### 3.1 Committed (`main` = `abhi-dev` = `ade12f9`)

- **Live tracking:** C920 single-target tracking with CSRT and a Kalman filter.
  Includes loss detection, reacquisition, JSONL telemetry and a
  drift-classifier pipeline.
- **Calibration:** a checkerboard intrinsics tool with quality gates. **No
  accepted intrinsics file is checked in.**
- **Simulation and control:** the fake plant, `BoundedPID` (DISABLED, HOLD and
  ACTIVE; 150 ms stale timeout), the MuJoCo model with the camera fixed to the
  base, and the camera → bearing → PID → MuJoCo integration with HOLD on loss.
- **Q-learning:** `TabularQAgent` with 81 error states and 25 position-step
  actions. It is a teaching model, not a trained controller.
- **Hardware evidence:** bench evidence and Pico firmware source, kept as
  records only.

### 3.2 Uncommitted and in scope

| Area | Files | Status |
| --- | --- | --- |
| YOLO-World offline study | `src/laser_turret/yolo_world.py`, `src/laser_turret/offline_perception/`, `config/yolo_world_offline.toml`, `docs/YOLO_WORLD_PERCEPTION.md`, `tests/test_offline_*.py` | Implemented and unit-tested with a scripted detector only. **Never run with real weights.** `ultralytics` is not installed. |
| Device selection | `src/laser_turret/accelerator.py` | Picks CUDA, then MPS, then CPU, and sets `PYTORCH_ENABLE_MPS_FALLBACK`. Tested only with a fake `torch`. **No real MPS run yet.** |
| Tossed-object simulation and PPO | `src/laser_turret/simulation/skeet.py`, `src/laser_turret/control/{skeet_envs,ppo,skeet_train}.py`, `config/skeet_ppo.toml`, `tests/test_simulation_skeet.py`, `tests/test_control_{ppo,skeet_envs,skeet_train}.py` | Implemented, tests pass. Trained weights are in `models/skeet_ppo/`, untracked and kept out of Git. **Agent 1, the tracker, is in scope** as a simulation controller to compare. Leave Agent 2, the firing decision, as it is; do not extend it. |
| Modified tracked files | `README.md` (one doc link), `pyproject.toml` (new `yolo_world` and `rl` extras, two console scripts), `src/laser_turret/control/README.md` (skeet section) | Review before committing. `pyproject.toml` is a shared contract. |

### 3.3 Uncommitted and out of scope: do not touch

- `src/laser_turret/turret/` (all modules), `config/live_turret.toml` and
  `tests/test_turret_hardware.py`. These form a live runtime that opens the servo
  and Pico serial ports. Do not run them, import them elsewhere, refactor them, or
  include them in commits unless the user explicitly says so.
- `.good-vibes/` is local editor tooling, not project code. Don't commit it.

### 3.4 Verified baseline (2026-12-22, Windows 11, Python 3.13.13)

`make` is **not installed** on this machine, so run the underlying commands:

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
python -m unittest discover -s tests                                          # 208 tests, OK
(cd hardware/bench && python -m unittest discover -s . -p 'test_*.py')        # 28 run, 3 errors
(cd hardware/pico_control && python -m unittest test_switch_controller.py)    # 9 tests, OK
git diff --check                                                              # clean
```

- **Bench errors:** all three are import failures. `servo_tracking_demo.py`
  imports `fcntl`, which exists only on POSIX. These are platform errors, not
  regressions, and they should pass on macOS or Linux.
- **Environment:**
  - `mujoco` imports.
  - `ultralytics` is missing.
  - OpenCV is `opencv-python` 4.13 **without CSRT**. CSRT needs
    `opencv-contrib-python`.

## 4. Remaining work, in priority order

### 4.1 Repository hygiene (small; do first)

1. **Broken links:**
   - `docs/SKEET_PPO.md` is referenced by `src/laser_turret/control/README.md`
     and a `pyproject.toml` comment, but doesn't exist.
   - `docs/LIVE_TURRET.md` is referenced by `docs/YOLO_WORLD_PERCEPTION.md`, but
     doesn't exist.
   - Ask the user whether to write `SKEET_PPO.md` as a simulation-only document
     or to drop the links. Do not write `LIVE_TURRET.md`.
2. **Calibration file path mismatch:**
   - `docs/CAMERA_CALIBRATION.md` writes
     `config/camera/c920_1280x720_intrinsics.json`.
   - `simulation/mujoco/README.md` uses `config/c920_intrinsics_1280x720.json`.
   - Standardize on the first one, the path the capture command writes. Also
     check the defaults in `scripts/run_live_vision_sim.py`.
3. **Joint limits disagree:**
   - The fake plant, the Q-agent soft limits and `simulation/mujoco/turret.xml`
     use ±90° pan and ±45° tilt.
   - The bench-checked envelope in `hardware/bench/servo_roles.json` is about
     ±40° pan and ±25° tilt. `skeet_envs.EpisodeConfig` already uses 40/25.
   - Reconcile everything to the bench envelope, label it provisional and cite
     the source. Never widen limits from a policy, the camera FOV or the
     simulation. Don't infer joint signs from screenshots.
4. **Bench tests on Windows:** `hardware/bench/` belongs to the hardware chat.
   Don't edit it. Document that `make test-bench` needs macOS or Linux.
5. **Conflicting branch guidance:** `CONTRIBUTING.md` says `nikil-dev` is the
   integration branch. `README.md` and `docs/PROJECT_CONTEXT.md` say to branch
   `codex/` off `main`. Ask the user which applies before creating branches.

### 4.2 Q-learning vs PID: reproducible training and evaluation

Gaps in `src/laser_turret/control/q_learning.py` today:

- No CLI, no policy save/load and no resume. `train_agent` only supports a
  linear epsilon decay.
- `compare_with_pid` trains and evaluates on the **same** bearings. That is a
  plumbing check, not a generalization result.
- Greedy selection is limited to already-visited actions (around line 276). This
  is non-standard Q-learning. Audit it, document it, and test the alternative
  before trusting any reported improvement.

Deliverables:

1. A `train` / `resume` / `evaluate` CLI with configurable episodes, seeds and
   epsilon schedule.
2. A versioned policy file with metadata: config hash, seed, code commit, bin
   edges, action grid and limits. Loading must reject incompatible checkpoints.
3. Separate train, validation and test scenario sets and seeds:
   - stationary, moving and reversing targets;
   - curved and tossed-object (ballistic) paths;
   - noise and delay;
   - temporary occlusion and reacquisition;
   - targets near the joint limits.
4. Frozen-policy evaluation (no table updates) against PID on the same held-out
   scenarios. Log tracking error, jerk/smoothness, control effort, latency, loss
   and HOLD behavior, and limit violations. **Report only measured gains.**

Acceptance:

- Deterministic for a given seed.
- Tests cover:
  - a save/load round-trip;
  - rejection of incompatible checkpoints;
  - frozen evaluation never changing the table;
  - rejection of NaN or invalid config;
  - stale or invalid input producing HOLD.

### 4.3 One controller interface for the vision-to-simulation path

- `src/laser_turret/integration/vision_sim.py` hard-codes
  `BoundedPID.update(...)`, while `TabularQAgent` exposes `command(...)`.
  - Add a small controller `Protocol` in `control/` that imports no vision code.
  - Write adapters for PID and the Q-agent.
  - Add `--controller pid|q --policy PATH` to `scripts/run_live_vision_sim.py`.
- Optional: put PPO Agent 1 (tracker) behind the same protocol. It needs target
  velocity and confidence inputs. If the vision path can't supply them honestly,
  keep the PPO comparison inside the tossed-object simulation (section 4.7).
- Preview display:
  - the reticle;
  - the requested vs simulated pose;
  - measured latency;
  - a visible loss/HOLD state.
- Support recorded replay and headless tests, so progress doesn't depend on the
  camera UI.

### 4.4 Webcam identification and timing

- Identify the C920 by name and backend instead of assuming index 0. On Windows
  that means DirectShow or MSMF; on macOS, AVFoundation.
- Log requested vs delivered resolution and FPS, frame timestamps, and capture to
  processing latency.
- Keep camera access in the frame-source layer
  (`src/laser_turret/detection/frame_source.py`).
- Codex can't observe the camera. Give the user exact commands to run, and record
  their results as user-reported.

### 4.5 YOLO-World

1. **Offline study on real footage:**
   - Install with `pip install -e '.[yolo_world,dev]'`. Ask the user before
     installing.
   - It needs recorded sessions plus the user's independent annotations
     (`laser-turret-annotate-track`).
   - Build the manifest, run `laser-turret-offline-perception run`, and report
     the measured numbers for this machine. Add M1 Pro numbers when available.
2. **Typed-object detector for the vision-to-simulation path:**
   - The operator types one or more object names, comma-separated, which become
     YOLO-World classes.
   - Person and face labels are refused using the existing rejection logic.
   - The selected detection feeds the existing single-target track, then the
     bearing, then the simulated controller.
   - Runtime modes are `VISION_ONLY` and `SIMULATION` only.
   - Test with a scripted detector.
3. **Apple Silicon:** the MPS path has only been tested with a fake `torch`.
   Verify it on the M1 Pro and record `mps_fallback_reason` if it falls back to
   the CPU.

### 4.6 Calibration and camera-to-axis geometry

- **Intrinsics:** the user prints the board and runs
  `laser-turret-calibrate-camera`. Review the result. Only commit the small
  accepted JSON, and only with the user's approval.
- **Extrinsics:**
  - The camera is fixed to the base, matching `base_camera` in the MJCF.
  - Add explicit camera-to-axis transform handling with `measured = false`
    flags.
  - State the boresight, direction and depth/parallax assumptions, with tests.
  - Never use CAD values as calibration.

### 4.7 Tracking comparison on tossed objects (simulation only)

- Use the ballistic trajectories in `simulation/skeet.py` to compare PID with
  lead, PPO Agent 1, and the Q-agent if it can be adapted. If it can't, say why.
- Use **tracking-only** metrics:
  - aim error over time;
  - fraction of time within ε;
  - jerk and control effort;
  - limit violations;
  - HOLD behavior on loss.
- Use held-out seeds. Firing metrics aren't needed for this comparison.

## 5. Boundaries

- **Hardware:**
  - Do not open serial ports, move servos, flash firmware, send any Pico
    command, or change wiring, homes or limits.
  - The separate hardware chat owns all device operations.
  - Physical camera-to-motor tracking needs a later explicit hardware handoff.
- **Optical source:**
  - No activation and no work on the firing path.
  - `config/default.toml` keeps `[optical_source] enabled = false`.
- **Targets:** people and faces are never selectable.
- **Layering:**
  - Perception never imports control, simulation or hardware code.
  - Control and simulation never import OpenCV or detector code.
- **Shared contracts:** `src/laser_turret/models.py`, `config/default.toml`,
  `docs/INTERFACES.md` and `pyproject.toml`. Change them in small separate
  commits, coordinated with the partner (Nikil).
- **Git:**
  - No commits, pushes or branch changes without the user's approval.
  - Keep recordings, weights, runs and the Hugging Face cache out of Git.
- **Physical values:** label every unmeasured value provisional. Never invent
  mass, inertia, limits, transforms or servo values.

## 6. Needs the user

- Running the camera commands and reporting what they see (section 4.4).
- The calibration capture with the printed board (section 4.6).
- Recordings and manual annotations for the YOLO-World study (section 4.5).
- Approval for package installs: the `yolo_world` extra and
  `opencv-contrib-python`.
- The branch decision (section 4.1, item 5).
- Whether to keep or delete:
  - the untracked `src/laser_turret/turret/` files;
  - `models/skeet_ppo/`;
  - about 6.9 GB of unused SAM 3 weights in the Hugging Face cache
    (`models--facebook--sam3`). Ask before deleting anything.

## 7. Done means

- The full test command set in section 3.4 passes, with the Windows `fcntl`
  caveat noted.
- New behavior has tests.
- The README and command docs are updated.
- The final report lists:
  - the exact commands run and what they printed;
  - what was measured vs what is provisional;
  - what still needs the user or the camera.
