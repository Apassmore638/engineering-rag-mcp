# Stepper Motor Tuning Guide

## Microstepping Configuration
Standard NEMA 23 axes use 1/16 microstepping (3200 pulses per revolution) to balance positional smoothness with holding torque. For vertical Z-axis loads exceeding 4 kg, drop to 1/8 microstepping and enable closed-loop stall detection.

## Acceleration Ramps
Set initial acceleration ramps to 1200 mm/s^2 for X/Y gantries and 600 mm/s^2 for Z stages. If missed steps occur during rapid traverses, reduce jerk limits by 25 percent before increasing RMS motor current.

## Power Management
Configure idle hold current reduction to 40 percent after 500 ms of inactivity to keep driver junction temperatures below 75 C during prolonged standby periods.
