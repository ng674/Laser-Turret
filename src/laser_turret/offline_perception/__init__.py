"""Offline recorded-video perception study: CSRT baseline vs YOLO-World.

This package reads recorded benign-object video only. It produces evaluation-only
records, optional masks, and reports. It never opens a camera, selects physical targets,
produces aiming references or bearings, or issues motor or optical commands, and it
does not import the control, simulation, integration, calibration, or hardware
layers. See docs/YOLO_WORLD_PERCEPTION.md.
"""
