# Photo/CAD alignment initialization — December 22, 2026

The user supplied IMG_3434, IMG_3436 and IMG_3437 with rulers and requested using
those with the current CAD. Photos support the camera being left of the laser
when looking forward from behind the build, and above the tilt shaft. They do
not establish exact optical-centre coordinates or angles: rulers and reference
points occupy different depths in oblique images. Personal photos remain local.

## Nominal CAD derivation

Read `cad/turret_v8_K1Max/cad/main.scad`, with millimetre units:

- Foundation thickness 8; pan mount Z=50 above it; horn gap 10.
- Tilt shaft line: Y=0, Z=8+50+10+39=107, parallel to CAD X.
- Pan axis line: X=0,Y=0. Their geometric intersection is (0,0,107), even
  though the metal horn is on the side of the tilt servo.
- Upper horn outer mounting face centre: (-31+3.2,0,107)=(-27.8,0,107).
- Rotating printed head mounting plane: (-31+10,0,107)=(-21,0,107).
- Camera lens proxy spans Y=-36..-39 at X=125,Z=8+145=153. Its midpoint
  (125,-37.5,153) is an **initialization choice**, not a measured entrance pupil.

In the runtime frame, forward is -CAD Y, firing-right is -CAD X, and up is +CAD Z.
Relative to the upper metal horn face the camera is nominally 37.5 mm forward,
152.8 mm left, 46 mm up. Relative to the common axis intersection the camera is
37.5 mm forward, **125 mm left**, 46 mm up. These use different origins; do not
mistakenly insert the horn-relative sideways distance into a common-axis model.

The experimental profile uses the common-axis seed `[0.0375,-0.125,0.046]` metres.
Yaw/pitch remain explicitly provisional at zero, `geometry.measured=false`, and
`light.boresight_verified=false`. Both physical modes continue to reject the seed.
Measured intrinsic calibration and verified servo directions are retained.

## Limits of the seed

The folding webcam clip, slotted pad, straps, printed tolerances and actual barrel
position can move the optics relative to the proxies. Also, the CAD laser line
is nominally 7 mm sideways from the common axis intersection; the current simple
pointing model assumes a beam from that intersection. That approximation must be
checked at the intended demo range and motion envelope, rather than claiming
precise general 3D pointing from the drawing. No physical calibration flag was
set solely from these photos or the CAD.

The next acceptance is actual camera/beam angular alignment at the demo range
and an observed pointing check. The user reports an approximate plastic-apple
body width of 75 mm; the profile now uses 0.075 m for box-size-based depth. No optical source or motor was activated for this review.
See `docs/verification/camera_alignment_seed.json` for provenance and coordinates.
