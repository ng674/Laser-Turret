# Servo voltage diagnosis — December 21, 2026

The latest tracking demo stopped 4.289 seconds after torque enable. Pan ID 2
reported 12.7 V, crossing the existing 12.6 V software cutoff. Feedback also
showed position 1900 (inside bounds), temperature 33 C, and status 0. Both
torque-OFF commands were acknowledged. Evidence:
`live_camera_servo_20261221_230420.jsonl`.

The subsequent diagnostic was read-only: both torque switches read 0 before
and after, with no torque, motion, configuration, or optical-source commands.
Two hundred feedback blocks per axis were collected over approximately ten
seconds. Full evidence: `voltage_diagnostic_20261221.json`.

| Axis | Reported stationary voltage | Position | Status |
| --- | --- | --- | --- |
| Pan ID 2 | 12.6 V in all 200 samples | 1900 throughout | 0 throughout |
| Tilt ID 1 | 12.6 V in 172 samples; 12.5 V in 28 | 1724 throughout | 0 throughout |

This establishes a reported baseline at/near the upper cutoff, not a confirmed
large transient or an independently measured overvoltage. No stationary sample
reproduced 12.7 V. Supply regulation/tolerance, sensor calibration/quantization,
and movement-related rail transients remain possible explanations. The data
do not identify which cause is present. They do not establish a capacitor,
filter, offset correction, or threshold increase as an appropriate fix.

Waveshare's memory map specifies register 62 as one byte in 0.1 V units.
The current decoder uses feedback byte 6 from the block starting at register
56, divided by ten. That matches the documented layout and units.

The product listing specifies 6–12.6 V, while the newer documentation lists
6–12 V and typical 12 V. Neither supports treating 12.7 V as an approved
operating point. No manufacturer ADC accuracy/tolerance specification has
been established to justify subtracting an offset from readings.

- https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation
- https://www.waveshare.com/st3215-hs-servo-motor.htm
- https://docs.waveshare.com/ST3215-HS_Servo_Motor

Software change: health failures now identify the axis and exact failed values
instead of the generic health/travel message. Voltage, temperature, travel and
status protections remain unchanged. There is no automatic recovery or restart.

Next: verify the actual E2 output/servo supply rail with an independent DC
voltage measurement before another movement run. A meter establishes steady
voltage and possible sensor offset; brief movement-related transients may need
min/max capture or an oscilloscope after the steady supply is verified.
Do not open the mains supply, use E3's 5 V supply as an assumed servo replacement,
or infer safe voltage merely from status 0. No motor test was rerun during this
diagnosis, and no electrical fix has yet been verified.

Later, at the user's explicit request, the live demo alone was changed to warn
at reported 12.7 V and stop above 12.7 V. This does not resolve the electrical
diagnosis or change manufacturer ratings/servo EEPROM protections. A subsequent
startup failure was a tilt ID 1 communication timeout, not a voltage rejection.
The live preview now retains visible fault reasons rather than closing.
