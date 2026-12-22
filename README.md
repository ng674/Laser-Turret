# Camera-Guided Turret

**CS 520: Principles of AI · Rutgers University · December 2026**
**Nikil Gokul (ng674) and Andy Chen (ac2155)**

A fixed webcam detects an apple, two feedback servos aim a low-power laser,
and a learned **WAIT/FIRE** agent decides when the object is stable enough for
an activation. The final demonstration repeats a move–hold–activate cycle within
one supervised session.

## Final project report

- **[Read the final report (PDF)](docs/report/CS520_Final_Report.pdf)**
- [Download the Overleaf source package](docs/report/CS520_Overleaf_Source.zip)
- [View the LaTeX source](docs/report/main.tex)

The report documents the primary agent, hardware, calibration, training,
physical observations, limitations, and separate PPO simulation experiments.
It includes 11 figures and a reproducibility/evidence appendix.

![Final supervised demonstration architecture](docs/images/system_architecture.png)

## What the agent does

The final physical demo combines:

1. **Perception:** pretrained YOLO-World finds the apple in the fixed C920 feed.
2. **Aiming:** camera calibration and approximate object size give pan/tilt goals;
   a bounded motor worker commands the ST3215-HS servos and reads their feedback.
3. **Decision:** a shallow CART tree chooses WAIT or FIRE from recent wobble and
   aligned dwell. It was trained through supervised imitation and is deterministic
   at inference time.
4. **Output:** independent readiness checks and a Raspberry Pi Pico control
   a Pololu switch for up to two seconds. Loss, motion, faults, or operator exit
   end the output.

The physical demo uses geometric aiming plus the learned tree, **not PPO**.
PPO tracking/firing policies and a tabular Q-learning baseline are separate
simulation experiments. The project does not establish reliable tossed-object
interception or unrestricted field-of-view coverage.

## Results at the reported snapshot

| Experiment | Recorded result | What it establishes |
| --- | --- | --- |
| WAIT/FIRE imitation | 300 held-out synthetic episodes; 83,581 decisions; 100% teacher agreement | Fidelity to the generated teacher labels, not physical hit accuracy |
| Estimated activation cycles | 512 starts and 313 full two-second completions for both teacher and learned model | Preserved baseline behavior on identical simulated traces |
| Camera intrinsics | 28 checkerboard views at 640 × 360; 0.1187 px RMS | Accepted camera calibration in this capture mode |
| Effective pointing fit | 18 fitting spots at two depths; 0.0724° RMS; two held-out errors of 0.0354° and 0.0858° | Local calibration consistency; approximate target dimensions remain provisional |
| Physical optical checks | Repeated central-region hits at two apple positions; a learned-mode confirmation completed its two-second request | Local supervised operation, not a measured broad-volume hit rate |
| PPO consideration | 86.0% simulated hits for PPO + PPO on 300 held-out tosses | Simulation performance only; active misses increased versus PPO + rule |
| Software checks | 354 tests: 277 project, 62 bench, 15 Pico | Software/emulated verification, separate from physical evidence |

The report and [numeric evidence](docs/verification/) retain interrupted attempts,
stress-test failures, and unresolved temperature/supply telemetry anomalies.

## Start without hardware

The dependency-free baseline runs on Python 3.11+:

```bash
git clone https://github.com/ng674/Laser-Turret.git
cd Laser-Turret
make demo
```

For the learned-model experiment and the full test suite:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[vision,sim,rl,yolo_world,dev]'
python scripts/train_wait_fire.py
make check
```

Training generates angular trajectories and never opens the camera, motors, or
Pico. To reproduce the reported artifact exactly, retain its saved configuration,
seeds, and environment; the generated-data metrics are not a camera benchmark.
See [learned WAIT/FIRE documentation](docs/LEARNED_WAIT_FIRE.md).

For camera perception and the experimental live runtime, follow
[the live-runtime guide](docs/LIVE_TURRET.md). The `yolo_world` extra above
includes the pinned text-encoder dependency.
The tested macOS dependency snapshot is in
[requirements/agent-macos-tested.txt](requirements/agent-macos-tested.txt).

## Physical demonstration

The configured presentation entry point is
[`scripts/Learned Apple Demo.command`](scripts/Learned%20Apple%20Demo.command).
It loads the accepted tree and the versioned
[physical-demo profile](config/camera/physical_demo.toml), opens a fullscreen
preview, and repeats until Q, a fault, or its session budget ends.

This launcher is specific to the assembled rig, calibrated camera mode, saved
homes, wiring, and explicit USB paths. It operates real hardware; it is not the
quick start for a new installation. Read the [current hardware state](hardware/CURRENT_STATE.md)
and [demo behavior](docs/LEARNED_WAIT_FIRE.md) first. Generic defaults remain
vision-only and do not silently adopt the demonstration profile.

Pan is ID 2 (home 1869, encoder bounds 1414–2324); tilt is ID 1 (home 1712,
bounds 1428–1996). The motor lease is 300 ms and the Pico heartbeat is 250 ms.
The normal pulse command retains its 100 ms cap; the separately armed supervised
continuous mode supports the demo's two-second interval. Thermal, voltage,
travel, and stale-input cutoffs remain enabled.

## Repository guide

| Location | Contents |
| --- | --- |
| [`src/laser_turret/`](src/laser_turret/) | Perception, tracking, calibration, controllers, simulation, hardware adapters, and learned agent |
| [`tests/`](tests/) | Unit and integration checks |
| [`config/`](config/) | Runtime profiles, accepted camera calibration, and WAIT/FIRE model |
| [`models/skeet_ppo/`](models/skeet_ppo/) | Versioned PPO policy bundle and original training history |
| [`hardware/`](hardware/) | Delivered configuration, firmware, bench tools, and selected evidence |
| [`cad/turret_v8_K1Max/`](cad/turret_v8_K1Max/) | OpenSCAD design, print exports, and clearance checks |
| [`docs/report/`](docs/report/) | Final PDF, editable source, and Overleaf package |
| [`docs/verification/`](docs/verification/) | Reviewed numeric experiment records |
| [`runs/`](runs/) | Ignored machine-local run output and raw captures |

## Documentation

- [Current project context](docs/PROJECT_CONTEXT.md)
- [System architecture](docs/ARCHITECTURE.md) and [interface contracts](docs/INTERFACES.md)
- [Learned WAIT/FIRE model](docs/LEARNED_WAIT_FIRE.md)
- [Pointing calibration](docs/POINTING_ALIGNMENT.md) and [camera calibration](docs/CAMERA_CALIBRATION.md)
- [PPO simulation](docs/SKEET_PPO.md) and [offline perception study](docs/YOLO_WORLD_PERCEPTION.md)
- [Course/project map](docs/COURSE_MAP.md) and [next evaluations](docs/ROADMAP.md)
- [CAD handoff](cad/turret_v8_K1Max/START_HERE.md)
- [Contribution guidelines](CONTRIBUTING.md)

Older integration and procurement documents are historical records, not the
current demo's operating instructions. The report describes code snapshot
[`f061350`](https://github.com/ng674/Laser-Turret/tree/f0613508011404fa1e21c994b8ae06da044795fd).
Raw recordings, local detector caches, and personal checkpoints are excluded
from Git. Selected report photographs and reviewed policy/evaluation artifacts
are deliberately included.
