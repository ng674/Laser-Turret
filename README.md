# Laser Turret Research Platform

An open, work-in-progress robotics project for camera-based object detection,
multi-object tracking, pan/tilt simulation, and eventual laser-free
hardware-in-the-loop testing.

The project combines a Python perception stack with an OpenSCAD mechanical design
and a planned MuJoCo digital twin. The immediate focus is reliable object tracking
from recorded and live camera frames, followed by calibrated visual servoing in
simulation.

> **Project status:** active development. The current repository includes live
> and recorded tracking, a measured-intrinsics calibration workflow, an
> articulated MuJoCo model, a bounded controller baseline, and complete V8
> CAD/print handoff. Physical motion control remains disabled and under
> development.

![V8 turret assembly preview](cad/turret_v8_K1Max/reference/V5_assembly.png)

## Agent experiment on nikil-dev — 2026-12-22

The abhi-dev PPO solution is merged into this experimental branch alongside the
existing Q-learning/PID and physical bench tools. Main is preserved. Read
[the integration assessment](docs/AGENT_INTEGRATION.md) for requirements coverage,
measured results, limitations and the remaining physical calibration gates.
[Live preview instructions](docs/LIVE_TURRET.md) and
[simulation training instructions](docs/SKEET_PPO.md) describe the new entrypoint.
The user subsequently requested an operator-armed learned firing extension.
It is available only through explicit fire mode after measured camera/sign/beam
alignment gates; vision and motors modes remain optical-output-free. See
[the staged hardware test plan](docs/HARDWARE_TEST_PLAN.md).

## Current integration handoff — 2026-12-21

Start new software work from `main`. The preserved local webcam/simulation
preview changes and the partner's tabular Q-learning implementation are integrated.
The next task is reproducible Q-learning training/evaluation and connecting a
working C920 stream through the common simulated-controller interface. Read
[`docs/QLEARNING_WEBCAM_HANDOFF.txt`](docs/QLEARNING_WEBCAM_HANDOFF.txt) and
[`hardware/CURRENT_STATE.md`](hardware/CURRENT_STATE.md) before continuing.

Standalone servo and Pico bench work has progressed beyond the original
procurement notes. It does not enable physical actuation from the vision pipeline.
That December 21 handoff is historical; current hardware status is in
`hardware/CURRENT_STATE.md`.

## Goals

- Detect approved objects in recorded or live camera frames.
- Maintain stable identities through motion, noise, and short occlusions.
- Estimate image-space position and velocity with uncertainty.
- Convert calibrated image observations into pan/tilt bearings.
- Test controllers against a reproducible two-axis MuJoCo digital twin.
- Transfer validated behavior to a bounded, laser-free physical prototype.
- Preserve experiment configuration, inputs, metrics, and timing for evaluation.

## Current capabilities

- Typed `Detection` and `TrackSnapshot` data contracts.
- Dependency-free constant-velocity Kalman filter.
- Multi-object nearest-neighbor association with confirmation and expiry.
- Synthetic tracking demo, including a missed-detection interval.
- C920 live single-target CSRT tracking with recorded video and timestamped JSONL telemetry.
- Conservative loss detection and automatic non-person target reacquisition.
- Session-level drift labeling, feature export, and interpretable logistic-regression baseline.
- Quality-gated C920 checkerboard intrinsic calibration.
- Live camera-track-to-MuJoCo visual-servo integration with safe lost-target hold.
- Unit tests for filter and track lifecycle behavior.
- Versioned runtime and safety configuration.
- Complete V8 OpenSCAD source, individual STL exports, print batches, references,
  and validation reports.
- Consolidated hardware, parts, and procurement context.

## System architecture

```text
camera/video
    |
    v
detector -> association + Kalman filtering -> confirmed tracks -> target policy
                  |                                  |
                  v                                  v
            logs and metrics                camera calibration
                                                     |
                                                     v
                                            desired pan/tilt bearing
                                                     |
                                    +----------------+----------------+
                                    |                                 |
                              fake/MuJoCo plant             disabled hardware path
                                    |                                 |
                                    +------------ telemetry ----------+
```

Perception, calibration, control, simulation, and hardware adapters are separate
layers connected by timestamped interfaces. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and
[`docs/INTERFACES.md`](docs/INTERFACES.md) for coordinate and message contracts.

## Quick start

Requirements:

- Git
- Python 3.11 or newer
- `make`

Clone and run the dependency-free baseline:

```bash
git clone https://github.com/ng674/Laser-Turret.git
cd Laser-Turret

make test
make demo
```

The demo prints one tracked object's filtered position, velocity, confirmation
state, and missed-frame count.

### Optional development environments

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Install only the components needed for your task:

```bash
# OpenCV and NumPy
python -m pip install -e '.[vision,dev]'

# MuJoCo and Gymnasium
python -m pip install -e '.[sim,dev]'

# PyTorch and Torchvision experiments
python -m pip install -e '.[ml,dev]'
```

Simulation dependencies can also be installed and verified with:

```bash
make setup-sim
make check-sim
```

For the next measured camera-to-simulation increment, print the included C920
checkerboard and follow [`docs/CAMERA_CALIBRATION.md`](docs/CAMERA_CALIBRATION.md).

## Repository layout

```text
.
├── src/laser_turret/       Python package
│   ├── detection/          Frame sources and detector adapters
│   ├── tracking/           Association and state estimation
│   ├── evaluation/         Replay and perception metrics
│   ├── control/            Bounded controller implementations
│   └── simulation/         Fake-plant and MuJoCo adapters
├── tests/                  Unit and integration fixtures
├── config/                 Versioned runtime defaults
├── data/                   Dataset manifests and local data layout
├── simulation/             MJCF, simplified assets, and scenarios
├── cad/turret_v8_K1Max/    OpenSCAD, STL, 3MF, and validation package
├── hardware/               Parts ledger and procurement context
├── docs/                   Architecture, interfaces, roadmap, and course map
├── scripts/                Environment setup and verification
├── models/                 Local model weights (not committed)
└── runs/                   Local experiment output (not committed)
```

## Mechanical design

The current mechanical source of truth is
[`cad/turret_v8_K1Max/cad/main.scad`](cad/turret_v8_K1Max/cad/main.scad). It
models the foundation, pan carrier, tilt head, separate camera mount, electronics
tray, and provisional servo interfaces.

The print package contains two K1 Max print batches plus individual backup STLs.
Mechanical dimensions, servo/horn interfaces, joint limits, mass properties, and
camera extrinsics remain provisional until delivered components are measured.
Grouped print meshes should not be used directly as articulated simulation bodies.

See [`cad/README.md`](cad/README.md) and
[`cad/turret_v8_K1Max/START_HERE.md`](cad/turret_v8_K1Max/START_HERE.md).

## Hardware context

The repository includes a parts ledger, procurement review, and original parts
worksheet under [`hardware/`](hardware/). These files document current selections
and unresolved interfaces; they are not a checkout-ready or physically qualified
bill of materials.

The first physical milestone is intentionally laser-free: camera, clamped
structure, servos, controller, feedback logging, independent stop controls, and
an LED dummy or screen reticle.

## Roadmap

1. Recorded-video detector and evaluation pipeline.
2. Robust multi-object tracking and loss/reacquisition metrics.
3. Camera intrinsics and camera-to-joint calibration.
4. Dependency-free two-axis plant and deterministic controller baseline.
5. CAD-derived MuJoCo model with randomized dynamics.
6. Simulation comparison of deterministic and learned policies.
7. Laser-free hardware-in-the-loop validation.

The detailed milestones and acceptance gates are in
[`docs/ROADMAP.md`](docs/ROADMAP.md).

## Evaluation

Implemented perception evaluation includes sample rate, processing latency,
center error, bounding-box IoU, jitter, loss, and reacquisition timing. The drift
classifier pipeline reports confusion counts, precision, recall, accuracy, and
F1 on whole-session splits. Additional planned perception metrics include
identity switches and fragmentation. Simulation metrics include pointing error,
overshoot, settling time, limit violations, control effort, and target-loss behavior.

Recordings are split by session rather than adjacent frames to avoid data leakage.
Raw recordings, trained weights, and generated run output remain outside Git;
manifests and small deterministic fixtures are versioned.

## Safety and scope

- Default operating modes are `VISION_ONLY`, `SIMULATION`, and
  `HARDWARE_DISABLED`.
- People and faces are not eligible target classes.
- Perception code cannot directly issue motor commands.
- Stale, invalid, low-confidence, or lost targets produce `HOLD` or disabled
  output rather than continued prediction-driven motion.
- Physical motion requires conservative joint/rate limits, a clamped base,
  manual enable, and an independent stop.
- Physical optical output requires explicit fire-mode opt-in and manual arming;
  default modes do not connect an optical source. See docs/LIVE_TURRET.md.

## Documentation

- [Project architecture](docs/ARCHITECTURE.md)
- [Software and hardware interfaces](docs/INTERFACES.md)
- [C920 camera calibration](docs/CAMERA_CALIBRATION.md)
- [YOLO-World offline perception study](docs/YOLO_WORLD_PERCEPTION.md)
- [Incremental roadmap](docs/ROADMAP.md)
- [CS 530 technique map](docs/COURSE_MAP.md)
- [Project context](docs/PROJECT_CONTEXT.md)
- [CAD overview](cad/README.md)
- [Hardware and parts context](hardware/README.md)
- [Contribution guidelines](CONTRIBUTING.md)

## Contributing

Run the repository checks before opening a pull request:

```bash
make check
git status --short
```

Keep changes focused, add tests for behavioral changes, document provisional
physical values explicitly, and avoid committing recordings, generated runs, or
model weights. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the branch and review
workflow.
