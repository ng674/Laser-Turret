# Effective pointing calibration

The current demo uses the versioned
[`physical_demo.toml`](../config/camera/physical_demo.toml) and the accepted
640 × 360 C920 intrinsics. Servo direction signs were operator-confirmed.

The final effective transform uses two approximately 7 × 7 cm box-face scans at
about 0.438 m and 0.331 m camera depth. Nine spots per depth fit the model; the
tenth at each depth was held out. Fit RMS is 0.0724°, maximum 0.1604°, and the two
held-out errors are 0.0354° and 0.0858°. Later repeated pulses passed central-region
checks at two apple positions, followed by a full-duration learned-mode check.
See [numeric observations](verification/pointing_repair_20261222.json) and
[the report](report/CS520_Final_Report.pdf).

This is an effective optical fit using approximate target dimensions, not an
independent mechanical survey or proof of accuracy everywhere. The generic live
profile remains separately gated; do not copy acceptance flags into an unmeasured
setup. Changing mounts, target dimensions, or capture mode requires revalidation.

## Historical plate-selection workflow

The workflow below records the earlier 44 × 33.5 cm plate preparation. Its old
pending-calibration statements describe that stage; the two-depth measurements
above supersede them for the final supervised demo.

## Measure the stationary target plane

User reports the rectangular wooden plate is **44 cm wide by 33.5 cm high**.
Keep E15 OFF, prop it firmly and leave a visible image border around its edges.
Run:

```bash
.venv/bin/python scripts/locate_alignment_plate.py --width-cm 44 --height-cm 33.5
```

The tool opens only the camera and freezes one view. Click outer corners clockwise:
top-left, top-right, bottom-right, bottom-left. The fourth valid click saves
automatically; Enter can retry an existing selection. For rounded
corners, select where the straight outer edges would meet, rather than an inner
groove or arbitrary point on the curved edge. Right-click undoes a selection;
R captures a fresh view if the plate has moved. Q cancels without accepting it.
The size must refer to those same straight outer edges.

Selections and rejection reasons are recorded even on cancellation. Hiding the
window no longer silently cancels. The fit uses IPPE initial poses followed by
standard LM refinement before applying the unchanged 2 px error gate.

The fit uses accepted camera intrinsics/distortion and checks finite dimensions,
convex corner order, clipping, target area, positive depth and reprojection error.
Results and the reference image stay under ignored `runs/hardware_checks/`.
The rectangle-to-camera pose is measured from the selection; **it is not the
camera-to-servo transform** and cannot enable physical tracking or firing.
Before any later optical check, confirm the target has not moved relative to
this reference. Pixel-to-plane intersections reject rays outside the rectangle.

## What is still required

Observed servo-angle/beam-point correspondences are needed to establish the
actual camera-to-pointing mapping. Camera/target pose alone and CAD positions do
not qualify this. Do not set `geometry.measured` or `boresight_verified` merely
because a plate pose was saved. Initial beam checks must remain bounded and
operator-supervised; subsequent validation needs independent positions/ranges,
live target tracking, loss/stop checks, and fault-free demo repetitions.

The user's saved selection passed at 1.477 px after refinement; no new clicks
were required. The estimated target centre is about 0.495 m along the camera
optical axis. Camera-to-servo extrinsics and beam alignment remain unqualified.

The new target geometry is tested with synthetic tilted rectangles, camera
lens distortion, metric point reconstruction and invalid/outside selections.
The complete `make check` run passes 322 tests at this preparation stage.
