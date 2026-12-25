# Industrial Safety Interlocks

## Emergency Stop Circuit
All automated cells incorporate a dual-channel hardwired E-stop relay meeting Category 3 / Performance Level d. Opening any enclosure interlock door drops servo enable power within 15 milliseconds while maintaining read-only PLC telemetry.

## Thermal Cutout Thresholds
Thermal cure chambers enforce a software warning alert at 205 C and an independent hardware cutout thermostat at 225 C. Fault recovery requires manual operator acknowledgement after chamber temperature falls below 150 C.

## Watchdog Heartbeat
Supervisory software services publish a heartbeat every 1000 ms. If the cell PLC misses three consecutive heartbeats, motion commands are halted safely and an operator alert is raised.
