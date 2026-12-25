# OPC UA & MQTT Telemetry Specification

## Topic Hierarchy
All shop-floor sensors publish telemetry over MQTT using the standardized five-segment hierarchy:
`industrial/{plant}/{cell}/{deviceId}/{metric}`. Wildcards (`+`, `#`) are rejected at the ingestion gateway.

## OPC UA Polling Interval
High-frequency servo torque and vibration tags are sampled via OPC UA subscriptions at 250 ms intervals.
Thermal chamber thermocouples operate on a 2000 ms deadband subscription with a minimum change of 0.5 C.

## Retry and Backoff Policy
Edge gateways buffer up to 10,000 samples in local SQLite storage during network outages and drain batches of 250 records using exponential backoff starting at 1 second (capped at 60 seconds).
