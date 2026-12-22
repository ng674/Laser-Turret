# Pointing-alignment preparation

The 28-view 640x360 C920 intrinsic calibration is accepted. Servo signs were
operator-confirmed. Camera position is only a CAD/photo seed, and camera angles
and beam alignment are still unqualified. The physical-mode gates remain closed.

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
