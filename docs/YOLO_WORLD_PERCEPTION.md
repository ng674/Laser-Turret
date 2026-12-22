# YOLO-World offline perception study

**Status:** implemented and unit-tested with a scripted detector. It has not
been run with real YOLO-World weights on this machine yet, and no benchmark
results are checked in. This study replaced an earlier SAM 3 comparison: SAM 3
ran at about 2 fps on an RTX 5060 laptop GPU, far too slow for a live tracker.

The study compares the existing CSRT box tracker with **YOLO-World**, an
open-vocabulary detector prompted with text, on recorded benign-object video.
It measures box quality against independent ground truth and the compute cost
of each backend. The live turret (docs/LIVE_TURRET.md) uses the same detector
module, so this study is how detector settings get checked before they are used
live.

## Isolation

The code lives in `src/laser_turret/offline_perception/`, and the detector itself
in `src/laser_turret/yolo_world.py`. The study:

- reads recorded video files only. Camera indexes, device nodes, and stream URLs
  are refused;
- writes evaluation-only records under `runs/offline_perception/`. Those records
  have no aim, bearing, command, or hardware fields;
- does not import the control, simulation, integration, calibration, turret, or
  hardware layers, or the live tracker and camera source.
  `tests/test_offline_isolation.py` enforces this;
- rejects person and face labels even if someone adds them to the allow-list.

```text
recorded video + manifest ──> runner ──> CSRT baseline ───────┐
                                 │                            ├─> prediction records
                                 └─────> YOLO-World + assoc. ─┘          │
independent ground truth ──────────────────────────────────────> evaluation ─> report.md
```

## Setup

```bash
python -m pip install -e '.[yolo_world,dev]'
```

- The `yolo_world` extra installs NumPy, `opencv-contrib-python` (needed for
  CSRT), PyTorch, torchvision, and `ultralytics`. The first run downloads the
  `yolov8s-worldv2.pt` weights, about 25 MB. Ultralytics also fetches its CLIP
  text encoder the first time classes are set.
- **Apple Silicon (M1 Pro and later).** `device = "auto"` picks CUDA, then
  Apple's Metal (MPS) backend, then the CPU. On a Mac it selects `mps` when the
  installed PyTorch reports MPS as available (`python -c "import torch;
  print(torch.backends.mps.is_available())"`). The package sets
  `PYTORCH_ENABLE_MPS_FALLBACK=1` unless you have set it yourself, so operators
  MPS lacks run on the CPU instead of raising. If an inference call still fails
  on MPS, the engine switches to the CPU once and records
  `mps_fallback_reason` in `run.json`. FP16 (`half = true`) is CUDA-only.
  Install the standard macOS arm64 wheels (`pip install torch torchvision`).
  The CUDA wheel index is not for Macs.

## Building a dataset

1. Record a session with the live tracker (`laser-turret-live-track`). Each
   session directory holds `capture.mp4`, `tracks.jsonl`, and `session.json`.
2. Annotate sampled frames independently with
   `laser-turret-annotate-track <session>`.
3. Add the session to a manifest with a whole-session split:

```bash
laser-turret-offline-perception add-session runs/live_tracking/<session> \
    --manifest data/processed/benign-v1/manifest.json --dataset-id benign-v1 \
    --split test --provenance "C920, lab bench, 2026-12-20, recorded by the team" \
    --consent "Benign inanimate objects only; no people or faces are target data."
```

The prompt is the session's single `target_selected` box. The session label
(`apple`, `ball`, `cup`, ...) is YOLO-World's text prompt. Underscores become
spaces, and `[yolo_world.prompt_aliases]` can map a label to better text, for
example `calibration_target = "checkerboard"`. The manifest stores SHA-256
hashes of the video and annotations, and a run refuses to start if either has
changed.

## Running

```bash
laser-turret-offline-perception run --manifest data/processed/benign-v1/manifest.json
# options: --backend csrt|yolo_world (repeatable), --split test, --max-frames 300,
#          --annotated-video, --config config/yolo_world_offline.toml, --output DIR
```

Each run writes `run.json` (config, package versions, platform, accelerator, the
weights' SHA-256), `<backend>/<session>/predictions.jsonl`, `evaluation.json`,
`report.md`, and optionally `annotated/<session>.mp4`. In the overlay, the CSRT
box is green, the YOLO-World box is blue, and annotations are yellow.

## How YOLO-World is made comparable to a tracker

YOLO-World detects every instance of the prompted class in every frame. It does
not track. The backend turns its detections into a single-object track:

1. The manual prompt box starts the track. The prompt frame is reported with the
   prompt box, as for CSRT, and is not scored.
2. Each frame, detections of the prompted class with score at least
   `accept_confidence` are candidates. The predicted box moves with the last
   measured centre velocity, so a thrown object that moves several box widths
   per frame is still predicted in the right place.
3. The candidate with the highest IoU against the predicted box is taken if the
   IoU is at least `min_iou`. Otherwise the nearest centre within
   `gate_diagonals` box diagonals is taken; that gate widens after each miss.
4. After `max_missed_frames` consecutive misses the track is lost, and the rest
   of the session is `missing`. Like the offline CSRT baseline, it never
   reacquires, so both lose credit for the same kind of failure.

`confidence` in the records is the detector score of the associated box. Its
calibration has not been evaluated. YOLO-World produces no masks, so mask IoU and
boundary F are not applicable. The metric definitions are unchanged from the
original study: coverage, box IoU and success rate (a missing prediction scores
0), centre error, identity consistency, latency, inference FPS, and peak CUDA
memory. On MPS, memory is not reported.

## Verification so far

- The offline test suite covers the YOLO-World backend and association through a
  scripted detector. That includes class filtering, aliases, constant-velocity
  gating through a miss, loss without reacquisition, engine failures, and decode
  errors. It also covers device selection (CUDA, then MPS, then CPU) with a fake
  `torch`, and the runner passing each session's label to the backend.
- Not yet done: a run with real weights. `ultralytics` is not installed in this
  development environment, and no run on Apple Silicon has been made.

## Limitations

- Open-vocabulary detection quality depends on the text prompt. Check prompts on
  recorded footage before trusting them live.
- Detection cannot tell two apples apart. Association keeps the one closest to
  the prediction, and identity is not proven.
- Runtime has to be measured on the machine that runs the turret.
