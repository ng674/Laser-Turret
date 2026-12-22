# C920 intrinsic calibration

This procedure measures the camera matrix and lens distortion used by the
pixel-to-bearing adapter. Calibration is tied to one camera mode, so the live
tracker and calibration must both use 1280 x 720 unless a new calibration is
recorded.

## Print and verify the board

Print `output/pdf/c920_checkerboard_9x6_20mm.pdf`, page 1 only, at **Actual
Size / 100%** with every "fit" or scaling option disabled. The board has 9 x 6
inner corners and 20 mm squares. Measure the 100 mm verification bar with a
ruler; do not continue unless it is 100 mm to within normal printer/ruler
tolerance. Keep the sheet flat on rigid cardboard or foam board.

## Capture views

Install the vision environment and start the interactive capture tool:

```bash
python -m pip install -e '.[vision,dev]'
laser-turret-calibrate-camera \
  --camera 0 --width 1280 --height 720 --fps 30 \
  --output config/camera/c920_1280x720_intrinsics.json
```

Keep the C920 fixed. Hold the complete board in view and press `C` or Space to
accept a detected pose. Press `U` to remove the most recent view and `Q` to
calibrate. Capture at least 18 sharp, distinct views:

- board centered, then near each edge and corner of the image;
- close and far distances while every corner remains visible;
- left/right and up/down tilts, not only front-facing views;
- no repeated still poses, motion blur, glare, or bent paper.

The command saves every accepted frame and session metadata under
`runs/calibration/`. It writes the requested configuration file only when all
quality gates pass: view count, reprojection error, frame coverage, distance
variation, and pose diversity. A failed run leaves an `intrinsics_draft.json`
with explicit `quality_failures`; it must not be used by the live simulator.

## Acceptance and use

The accepted JSON contains `measured: true`, the actual image size, camera
matrix, distortion coefficients, per-view errors, coverage metrics, and the
board geometry. Review the saved frames before committing the small JSON file;
raw frame images remain local.

Run the camera-to-MuJoCo path with the measured file:

```bash
python scripts/run_live_vision_sim.py \
  --calibration config/camera/c920_1280x720_intrinsics.json
```

This calibrates camera intrinsics only. The camera-to-pan/tilt mechanical
transform, joint zeros, directions, and limits are separate measurements before
physical motion is enabled.

## nikil-dev operator-armed experiment

The December 22 connected C920 test found that 1280x720 capture fell back to
10 fps, while 640x360 / 30 fps worked. config/live_turret.toml now requests the
verified 640x360 mode. Use **640x360** for that experiment's accepted calibration:

```bash
laser-turret-calibrate-camera --camera-name "HD Pro Webcam C920" \
  --width 640 --height 360 --fps 30 \
  --output config/camera/c920_640x360_intrinsics.json
```

This uses the same name-addressed NV12 backend as the agent. Verify the C920
preview before capturing; the older --camera index path remains available.
The board and quality gates above still apply. Do not reuse the 1280x720 matrix
or merely change dimensions in its JSON. The existing main workflow is preserved.

A flat tablet or second-laptop display can show the checkerboard for this session.
Show the whole board, keep its zoom fixed, and measure one square's displayed
side. Pass that measured value with `--square-mm`; do not assume a screen
reproduces the PDF's nominal 20 mm squares. Avoid reflections, bending, or
changing the pattern size between views. Keep the C920 fixed while varying the
board position, distance and angle. The same quality gates still apply.

If a session fails only a coverage/diversity check, preserve its useful views:
pass `--resume-session runs/calibration/YOUR_SESSION` with the same named camera,
resolution, board dimensions and measured square size. The tool verifies those
settings, re-detects the stored corners and copies the frames into a new session.
Add the missing poses and press Q; the full unchanged quality gates run again.
The display shows captured-centre coverage versus the required X/Y spans.
