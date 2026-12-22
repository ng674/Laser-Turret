# Hardware context

This directory contains purchasing evidence and integration assumptions, not
approval to purchase, wire, or energize components.

- `PARTS.md`: consolidated engineering view of the parts and unresolved items.
- `PROCUREMENT.md`: dated procurement planning and budget notes.
- `reference/Laser_Turret_Parts.pdf`: original user-supplied parts sheet.
- `CURRENT_STATE.md`: current assembled hardware and unresolved integration work.
- `bench/`: existing standalone servo tools, saved roles/tuning and offline tests.
- `pico_control/`: exact installed switch-control firmware and validation evidence.

The original procurement notes are historical; the current-state file takes
precedence. Hardware scripts are manual bench tools, not commands to run during
the webcam/Q-learning software task. `make check` exercises their offline tests
without opening any serial devices or enabling outputs.

Mechanical source and printable files live under `cad/turret_v8_K1Max/`.

The first physical milestone is laser-free: camera, clamped structure, servos,
controller, feedback logging, manual stop, and LED dummy. Actual dimensions,
connector ratings, spline interfaces, fastener engagement, and supply behavior
must be verified from delivered components before physical integration.
