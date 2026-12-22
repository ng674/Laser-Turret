> **Historical integration assessment.** This records the initial PPO merge and its gates. For the final WAIT/FIRE demonstration, current physical evidence, and synchronized branches, use [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), [LEARNED_WAIT_FIRE.md](LEARNED_WAIT_FIRE.md), and [the final report](report/CS520_Final_Report.pdf).

> Snapshot of the original integration pushed as `34b6ae1`. After this push,
> the user explicitly requested operator-armed learned firing. The current
> [LIVE_TURRET.md](LIVE_TURRET.md) and [HARDWARE_TEST_PLAN.md](HARDWARE_TEST_PLAN.md)
> describe that extension and the subsequent connected-device checks. Statements
> below about disconnected ports and simulation-only firing apply to the original snapshot.

# Agent integration experiment on nikil-dev

Updated December 22, 2026. This experiment imports `abhi-dev` commit `42181d5`
without changing the working `main` checkout or its branch tip. Worktree:
`/Users/nikilgokul/.codex/worktrees/agent-integration-20261222/Laser-Turret`.

## What was integrated

- `nikil-dev` was **not** equivalent to main: it was three commits behind.
  It was fast-forwarded to `ade12f9`, then the latest local CSRT/physical bench
  fixes were preserved, and all of `abhi-dev` was merged with its history.
- The learned controller is **PPO**, not the educational tabular Q-agent.
  Both existing PID/Q code and the manual hardware tools remain available.
- The small trained tracker/firing checkpoints, original configuration and
  training/evaluation history are preserved under `models/skeet_ppo`. A manifest
  binds weights to their configuration and run metadata. YOLO/CLIP downloads and
  new training runs stay excluded from Git.
- The physical runtime is motor-only. The second agent's firing decisions are
  available in simulation and as preview markers. It cannot open the Pico or
  autonomously activate the physical source. Existing manual pulse tests remain
  separate; installed Pico firmware was not modified.

## Project requirement audit

| Requirement | Evidence / status |
| --- | --- |
| Agent with an explicit problem and goal | PPO tracker reduces pointing error on moving simulated objects; second policy chooses a simulated pulse time. Implemented. |
| Difficulty and related work | Tracking combines perception, state estimation and bounded control; fast real tosses are harder than the simplified simulation. See framing below. |
| Rules the agent learns | Tracker rewards alignment and penalizes error, motion, jitter and low confidence. Simulated firing policy trades hits/misses against delay. Implemented; hard limits are enforced outside the learned policies. |
| Training method and data | Generated noisy ballistic tosses, staged PPO training with the tracker frozen for the second policy, saved configuration/seeds/weights/history. Train/save/reload smoke test passed. |
| Perception and estimation | Typed-object YOLO-World plus association, 3D Kalman estimation and explicit camera geometry. Real MPS inference and recorded-input pipeline exercised. No independently annotated accuracy benchmark is supplied. |
| Learning algorithm and baselines | PPO, PID and lead-compensated PID evaluation retained; educational tabular Q-learning remains a separate baseline. No claim that PPO is superior on every metric. |
| Evaluation on unseen cases | New 300-episode evaluation at seed 30530, separate from training 530 and original evaluation 10530. Small result artifact committed. |
| Match actual hardware | Actual ID/home/encoder mappings, bus packets, voltage allowance and conservative soft bounds tested using a protocol emulator. Devices were disconnected during final read-only availability check; no physical motion test was performed. |
| Calibrated physical pointing / fast ball performance | **Not established.** Accepted camera intrinsics, measured camera-to-axis pose, sign verification, object size/range checks and observed real motion remain release gates. |

This satisfies a software/simulation agent demonstration. It does **not** establish
that the complete physical turret meets all real-world performance requirements.

### Project framing and prior work

The task is to choose pan/tilt actions that follow a moving object using visual
observations. A fixed webcam requires camera-to-axis calibration; keeping a
reticle near an image target is not proof of physically pointing at a nearby
3D object. Visual feedback control is established robotics work, and learned
active tracking has also been studied seriously:

- Chaumette and Hutchinson, [Visual servo control: basic approaches](https://experts.illinois.edu/en/publications/visual-servo-control-i-basic-approaches/).
- [End-to-End Active Object Tracking and Its Real-World Deployment via RL](https://arxiv.org/abs/1808.03405).

Our contribution is an accessible fixed-camera prototype, reproducible policy
experiments, and an honest comparison with conventional control—not a claim to
invent object tracking or to outperform all existing methods.

## Integration corrections

- Slow detector/text/model setup finishes before any motor port opens. Resource
  cleanup is registered before torque can be enabled, including partial failures.
- A separate motor process owns the serial port, validates timestamps/sequences,
  rate-limits commands, checks feedback independently, and torque-disables on
  lease expiry. Feedback IPC is throttled so a stalled UI cannot fill the pipe
  before the watchdog deadline. Ports are exclusive and never guessed.
- Freshness is checked after inference; stale/future/replayed observations,
  malformed actions and nonfinite configuration are rejected. Camera loss and
  missing targets HOLD rather than returning to an idle pose. Recovered targets
  need three valid frames before control resumes.
- Default physical soft range is +/-10 degrees pan and +/-5 degrees tilt. Hard
  bounds remain pan ID 2/home 1869/bounds 1414..2324 and tilt ID 1/home 1712/
  bounds 1428..1996. No wraparound shortcuts or EEPROM changes were added.
- The profile explicitly retains the user's **reported-voltage allowance of
  12.7 V**. This is not a supply fix or a manufacturer-approved voltage rating;
  original product listing max is 12.6 V. Sensor offset/true rail voltage is
  unresolved. The generic driver defaults to 12.6 V.
- macOS capture addresses **HD Pro Webcam C920 by name** using FFmpeg, with a
  latest-frame mailbox. It refuses missing/ambiguous cameras rather than falling
  back to FaceTime. Explicit verified indices remain available via `--camera`.
- Recorded replay is vision-only and cannot open the physical motion path.

## Verification and actual results

Evidence is in `docs/verification/`:

- New 300-toss evaluation: median true tracking error **PPO 2.70 degrees**,
  **lead-PID 2.42 degrees**, **plain PID 4.92 degrees**. All had zero simulated
  limit contacts. PPO did not beat lead-PID on median error on these seeds.
- Real YOLO-World MPS probe: roughly **14–16 ms** per warm inference on one
  recorded frame, no CPU fallback. This excludes capture and the rest of the
  pipeline and is not a detection-accuracy benchmark.
- Real recorded-input pipeline: matching `cell phone` prompt detected the object
  in 116/116 processed frames and generated simulated references in 97; the rest
  held for acquisition/recovery/rate checks. An intentionally mismatched bottle
  prompt mostly held, demonstrating why the chosen prompt matters. This is not
  an independently annotated generalization score or a real motor test.
- Unit/integration coverage includes real saved PPO inference, protocol-emulated
  motor packets, homes/IDs, enable ordering, partial enable failure, loss/re-entry,
  slow inference, stale/replayed commands, watchdog expiry, calibration rejection,
  named-camera selection, corrupted checkpoints, and absence of optical writes.
- The environment and commands are recorded in `docs/verification/test_summary.json`
  and `requirements/agent-macos-tested.txt`. No models or devices are silently
  downloaded/opened by tests; the explicit one-frame probe downloaded official
  YOLO/CLIP weights into the ignored cache.

The supplied policies trained on targets **3–4.5 m away**, with provisional
geometry/dynamics. The proposed few-foot demonstrations are a domain change.
Calibration and additional evaluation/retraining are needed before claiming
transfer. True frame-exposure latency, physical servo error and labeled tossed-
object detection quality were not measured in this experiment.

## Use and next gates

See [LIVE_TURRET.md](LIVE_TURRET.md) for preview/replay and motor-mode commands,
and [SKEET_PPO.md](SKEET_PPO.md) for simulation training/evaluation. Start in
vision mode, compare PPO and PID on the same input, then obtain accepted measured
calibration and verify directions using the separate small aim check. Only then
run a laser-disconnected, operator-enabled small physical comparison.

There is no full optimizer/RNG resume feature: checkpoint loading supports frozen
evaluation and inference, while the training CLI starts a fresh training run.
Do not describe it as exact training resume. Main was not changed or pushed;
this experiment is committed locally on nikil-dev.
