# Alexey telemetry scenario

This package contains one gold telemetry stream for 2024-10-16.

Files:
- alexey_day_2024-10-16.telemetry.jsonl — ordered event stream
- manifest.json — lightweight manifest

Notes:
- Events are device/service observable, not high-level human summaries.
- Cash tip at dinner is intentionally omitted because it may be invisible to devices.
- Rose purchase is omitted from same-day telemetry because it happened the previous evening.
- Metro travel is represented only by coarse location transitions because there was no individual fare charge event.
