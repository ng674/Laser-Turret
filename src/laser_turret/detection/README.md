# Camera detection workspace

This package owns camera/video frame sources and detector adapters. It must not
import simulation, control, serial, or hardware modules.

## Live manual-target baseline

The first camera increment is an explicitly initialized, single-object tracker.
It does not classify arbitrary objects and it does not produce 3D coordinates.
The operator selects one approved non-person object, CSRT updates its image-space
bounding box, and the dependency-free Kalman filter estimates a smooth center
and pixel velocity.

Install the vision environment with Python 3.11–3.13:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[vision,dev]'
```

Run the live viewer from the repository root:

```bash
laser-turret-live-track --label bottle
```

Controls:

- `S` or `Space`: freeze the current frame and draw a target box.
- `Enter` or `Space`: accept the box in OpenCV's selection window.
- `C`: cancel the selection.
- `R`: reset a track.
- `Q` or `Escape`: save and quit.

Each run writes `capture.mp4`, `tracks.jsonl`, and `session.json` under
`runs/live_tracking/`. Raw video is excluded from Git. `tracks.jsonl` uses
session-relative monotonic timestamps; wall-clock time appears only in session
metadata.

While a target is tracked, `appearance_observation` events record rolling
template-correlation, HSV-histogram, aspect-ratio, and combined confidence
features every five frames. These are telemetry for drift-classifier training;
they do not yet remove aim or declare loss. Reference updates are rejected below
a conservative combined score of 0.55 so obvious background drift is not learned.
Dataset export also replays labeled frames against the immutable initial target
selection. Keeping both anchor and rolling-reference features exposes cases where
the adaptive reference has accidentally learned a wrong background patch.

## Drift-classifier dataset and baseline

Record at least three separate sessions containing normal tracking, partial
occlusion, deliberate removal, and background drift. Label the tracker box (not
the object class) in each session:

```bash
laser-turret-label-drift runs/live_tracking/<session-directory>
```

Use `G` for a correct box, `D` for drift, `U` for an uncertain frame, and `Q` to
save a partial annotation session. Running the same command again resumes at the
remaining frames. The sampler includes regular observations and oversamples the
observations immediately before `tracker_invalid` events.

Export all labeled sessions into one dataset. Whole sessions—not adjacent
frames—are assigned to train, validation, and test splits. When at least three
recordings contain both good and drift labels, the exporter places a mixed
session in every split so validation can calibrate a meaningful threshold while
preserving strict session isolation:

```bash
laser-turret-export-drift-dataset \
  runs/live_tracking/<session-a> \
  runs/live_tracking/<session-b> \
  runs/live_tracking/<session-c> \
  --output data/processed/drift_v1/drift_features.csv
```

Train the transparent NumPy logistic-regression baseline:

```bash
laser-turret-train-drift \
  data/processed/drift_v1/drift_features.csv \
  --output models/drift_logistic_v1.json
```

The JSON artifact contains standardization parameters, coefficients, threshold,
dataset hash, hyperparameters, session IDs, confusion counts, precision, recall,
and F1 for every split. The model is deliberately offline-only and does not
control live loss declarations until held-out-session acceptance criteria are
defined and passed.

Threshold selection is safety-oriented. A validation split containing both
classes maximizes validation F1; a clean-only validation split raises the
threshold above its highest observed drift probability to force zero validation
false positives. Test data is never used to select the threshold.

Evaluate a saved session with:

```bash
laser-turret-evaluate-track runs/live_tracking/<session-directory>
```

The evaluator writes `evaluation.json` and reports effective sample rate,
processing latency, loss events, immediate-pointer error, Kalman offset, and an
estimated Kalman lag. The yellow crosshair is the immediate current bounding-box
center. The smaller cyan point is the filtered estimate retained for comparison;
it is not used as the live aim pointer.

Create independent ground-truth boxes for a session before evaluating accuracy:

```bash
laser-turret-annotate-track runs/live_tracking/<session-directory>
laser-turret-evaluate-track runs/live_tracking/<session-directory>
```

The annotator samples up to eight video frames and never displays the tracker's
box. Draw a tight box and press `Enter` for each frame. The evaluator then adds
true center error, bounding-box intersection-over-union (IoU), and success rate
at IoU >= 0.50.

## Automatic reacquisition baseline

When CSRT reports loss, or when less than 90% of its box remains observable in
the image, the live viewer removes the aim point and learns a short
empty-scene background from the first safe, stable loss frames. It then combines foreground change,
connected-component shape consistency, HSV color histograms, and multi-scale
normalized template correlation. A candidate must exceed the configured score
and remain spatially consistent before CSRT is restarted. This is a deliberately
observable handcrafted baseline; it will later sit behind the same interface as
learned detection and re-identification.

Useful tuning options:

```bash
laser-turret-live-track \
  --label bottle \
  --reacquire-threshold 0.88 \
  --foreground-reacquire-threshold 0.70 \
  --reacquire-confirmations 15
```

Manual `S` reselection remains available. During loss/search there is no aim
point, and each automatic recovery records its component scores in
`tracks.jsonl`.

Automatic search is hard-blocked whenever the built-in safety gate confirms a
frontal face with eye evidence or more than 2% of the image is changing between
frames. Foreground proposals connected to a frame edge are also rejected, which
prevents a hand entering from the edge and holding the object from being treated
as the object alone. The target should be set down and the operator should
withdraw; the candidate must then remain valid for 15 consecutive safe frames
(approximately 0.5 seconds at 30 fps). These are
conservative VISION_ONLY development heuristics, not a substitute for the full
learned person detector required before any physical pointing experiment.

The UI reports measured capture FPS. Treat a red value below 27 fps as a failed
camera-mode or processing-rate failure, not as valid motion data. Capture and
logged coordinates remain 1280x720; CSRT defaults to a 0.5-scale 640x360 working
image and the UI defaults to a 640x360 preview so both tracking and display can
keep pace with the camera. Capture, tracking, recording, logging, and the pointer
update on every frame by default. ROI selections are converted back to
full-resolution coordinates. On the current C920 setup, manual exposure near
1/58 second prevents low-light frame-rate reduction.
