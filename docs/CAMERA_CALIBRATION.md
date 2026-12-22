# C920 intrinsic calibration

## Accepted final-demo calibration

The current physical-demo camera mode is **640 × 360**, with a requested 30 fps,
selected by the name `HD Pro Webcam C920`. The accepted file is
[`config/camera/c920_640x360_intrinsics.json`](../config/camera/c920_640x360_intrinsics.json):
28 views, a 9 × 6 inner-corner board, measured 21 mm squares, and 0.1187 px RMS
reprojection error. This supersedes early 1280 × 720 / 20 mm planning examples.
Do not rescale a matrix or change a JSON image-size field to qualify another mode.

The calibration is already included for this rig. Recalibrate if camera mode,
focus, lens configuration, or other relevant optical conditions change. Intrinsic
calibration alone is not the camera-to-turret transform or optical-hit validation;
see [POINTING_ALIGNMENT.md](POINTING_ALIGNMENT.md).

## Capture a new calibration

Install the vision environment and use a new output path so the accepted file
is not overwritten during an experiment:

```bash
python -m pip install -e '.[vision,dev]'
laser-turret-calibrate-camera --camera-name "HD Pro Webcam C920" \
  --width 640 --height 360 --fps 30 --square-mm 21 \
  --output runs/calibration/new_c920_intrinsics.json
```

Set `--square-mm` to the actual measured square side of the board you use;
21 mm describes the accepted session, not every board. A printed board must be
flat and its printed scale verified. A tablet or second-laptop display must keep
the whole board at fixed zoom and scale; measure its displayed squares and avoid
reflections. Keep the C920 fixed while moving/tilting the board.

Press C or Space to accept a detected pose, U to remove a view, and Q to fit.
Capture at least 18 sharp, distinct views: centre and edges, near and far, and
substantial tilts. Do not substitute repeated front-facing views for coverage.

Sessions save accepted frames and metadata under ignored `runs/calibration/`.
The output is accepted only when the unchanged view-count, reprojection,
coverage, scale, and pose-diversity gates pass. A rejected draft includes
`quality_failures`; do not mark it accepted manually. To continue an incomplete
session, use `--resume-session runs/calibration/YOUR_SESSION` with matching camera,
resolution, board dimensions, and measured square size. Settings are checked
and corners are detected again before adding new views.

## Use and interpretation

Accepted JSON records image dimensions, camera matrix, distortion, per-view
errors, coverage, and board geometry. Keep numeric results in Git; raw captures
remain local. The final demo profile explicitly loads the accepted 640 × 360
file. Earlier 1280 × 720 examples and provisional FOV previews are historical
experiments, not interchangeable calibrations.

For the camera-to-MuJoCo preview, use the measured file with
`scripts/run_live_vision_sim.py --calibration PATH`. For physical conclusions,
report checkerboard reprojection, effective pointing residuals, servo following
error, and observed optical placement separately: they measure different things.
