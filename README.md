# GPU Fleet Telemetry Monitor

DCGM-style datacenter GPU health monitoring in pure Python — **zero runtime
dependencies**. A seeded synthetic fleet streams per-GPU telemetry
(temperature, power, SM/memory clocks, ECC corrected/uncorrected deltas, Xid
events, NVLink errors, utilization); streaming detectors predict thermal
throttling and catch ECC/NVLink error-rate escalation, clock drops, and
training-job stragglers; every GPU gets a 0–100 health score and a
drain/maintenance recommendation with machine-readable reason codes.

> **All telemetry is synthetic.** No real GPU is queried and no number here
> is a measurement of real hardware. Nominal values (1830 MHz SM clock,
> 700 W cap, 83 °C throttle point) are H100-class illustrative constants.
> The point is the detection machinery — and measuring it honestly against
> planted-fault ground truth.

## Measured results (synthetic planted-fault evaluation)

64 GPUs × 360 simulated minutes = 23,104 samples, 15 planted faults
(3 each: thermal, ECC, clock-drop, straggler, NVLink), seed 42:

| Metric | Result |
| --- | --- |
| Faults detected **before** the severe event | **15/15 (100%)** |
| Detection lead time | mean **22.8 min**, median 21.3 min, range 14.5–37.8 min |
| Mean lead by kind | thermal 26.8 · ECC 34.6 · NVLink 20.3 · straggler 17.4 · clock-drop 15.0 min |
| False alerts | **0** in 294 healthy GPU-hours (0.00 per 100 GPU-hours) |
| Alert precision | 100% (75 deduplicated episodes, all on faulty GPUs after fault start) |
| Drain list at end of window | 15/15 faulty GPUs flagged, 0 healthy GPUs flagged |

Across 5 seeds (42, 7, 123, 2026, 99): **75/75 faults** detected before
their severe event, per-seed mean lead time 22.0–24.5 min, **0 false
alerts** in 1,470 healthy GPU-hours, drain list 75/75 faulty and 0 healthy.
Reproduce with `gpu-fleet-monitor evaluate --seed 42` (add `--json` for
machine-readable output) or `python examples/evaluate_fleet.py`.

"Severe event" is generator ground truth: throttling begins, uncorrected ECC
appears, clock deficit reaches ~22%, utilization collapses to straggler
level, or NVLink errors reach link-failure rates. Lead time is
`event − first matching alert`. Detector thresholds were calibrated on this
same synthetic model, so treat the perfect scores as "the detectors work as
designed on this simulation," not as a claim about real fleets — see
Limitations.

## Features

- **Synthetic fleet generator** — seeded and reproducible; per-GPU baselines
  with noise and slow thermal drift, healthy ECC/NVLink blips, and five
  planted fault kinds that degrade progressively from fault start to a
  severe event, then stay degraded.
- **Thermal-throttling prediction** — least-squares temperature slope over a
  12-minute window + power-headroom gate + projected minutes to the throttle
  point. Fires *before* the `throttled` flag is ever set.
- **ECC / NVLink escalation** — recent 10-minute error rate vs the preceding
  30-minute baseline (absolute-rate floor + ratio gate; the ratio gate is
  deliberately 3×, because an exponentially growing fault also inflates its
  own trailing baseline). Any uncorrected ECC is immediately critical.
- **Clock-drop detection** — sustained median SM-clock deficit vs nominal
  while busy; idle DVFS down-clocking and single-sample dips don't fire.
- **Straggler detection** — utilization vs the median of the GPU's
  training-job peers; a whole job slowing down together doesn't fire.
- **Xid events** — any Xid in the recent window (74 NVLink, 94/95 ECC, …)
  is critical.
- **Health score + drain recommendation** — transparent deduction model
  (every point lost maps to a named signal) → `OK` / `WATCH` /
  `DRAIN_AND_MAINTAIN` / `DRAIN_IMMEDIATELY` with reason codes.
- **Streaming monitor** — bounded per-GPU windows, alert deduplication with
  a 60-minute cooldown per (GPU, reason), and severity escalations that
  bypass the cooldown.
- **Fleet report export** — `build_fleet_report` freezes health, drain
  list, and alerts into one snapshot rendered as JSON (dashboards/CI),
  Markdown (ops summary), or CSV (one row per GPU, worst first).

## Architecture

```text
SyntheticFleetGenerator ──samples──▶ FleetMonitor ──▶ alerts (deduplicated)
  (seeded, planted faults,            │  per-GPU window, job-peer medians
   ground-truth event times)          ├─▶ detectors (pure functions)
                                      └─▶ health score + drain list
run_evaluation: generator + monitor, scored against ground truth
              (recall-before-event, lead time, false-alert rate, precision)
```

```text
src/gpu_fleet_telemetry/
  models.py      TelemetrySample, Alert, PlantedFault, GpuHealth, reason codes
  generator.py   FleetConfig + seeded synthetic fleet with planted faults
  detectors.py   thermal / ECC / clock / straggler / NVLink / Xid detectors
  health.py      0-100 health score, drain recommendation
  monitor.py     streaming ingest, dedup/cooldown, fleet health queries
  evaluation.py  planted-fault metrics (lead time, false-alert rate, ...)
  cli.py         gpu-fleet-monitor demo|evaluate
  stats.py       mean/median/percentile/least-squares slope (no numpy)
  report.py      fleet health snapshot -> JSON / Markdown / CSV
tests/           64 tests: generator, detectors, health/monitor, evaluation/CLI, report
examples/        quickstart.py, evaluate_fleet.py
```

## Quickstart

Requires Python 3.11+.

```bash
git clone https://github.com/shashank-builds-ai/gpu-fleet-telemetry-monitor.git
cd gpu-fleet-telemetry-monitor
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                              # 64 passed
gpu-fleet-monitor evaluate --seed 42
gpu-fleet-monitor demo --seed 42 --top 8
python examples/quickstart.py
```

Example output (`gpu-fleet-monitor evaluate --seed 42`):

```text
Planted-fault evaluation (synthetic fleet; not real GPU data)
Synthetic fleet: 64 GPUs x 360 min = 23,104 samples, 15 planted faults (seed 42)
Detected before severe event: 15/15 (100%)
Detection lead time: mean 22.8 min, median 21.3 min, range 14.5-37.8 min
  mean lead [clock_drop]: 15.0 min
  mean lead [ecc]: 34.6 min
  mean lead [nvlink]: 20.3 min
  mean lead [straggler]: 17.4 min
  mean lead [thermal]: 26.8 min
Alert episodes: 75 total, 0 false (0.00 per 100 healthy GPU-hours), precision 100.0%
Drain list at end: 15/15 faulty GPUs, 0 healthy GPUs incorrectly flagged
```

Python API:

```python
from gpu_fleet_telemetry import FleetConfig, FleetMonitor, SyntheticFleetGenerator

config = FleetConfig(num_gpus=64, duration_min=360, seed=42)
generator = SyntheticFleetGenerator(config)
dataset = generator.generate(generator.plant_faults(15))

monitor = FleetMonitor()
alerts = monitor.ingest_many(dataset.samples)
for health in monitor.drain_list():          # worst first
    print(health.gpu_id, health.score, health.recommendation, health.reason_codes)
```

## Fleet health report export

`build_fleet_report(monitor)` freezes the monitor's current state —
per-GPU health/recommendations, drain list, alert counts by reason and
severity — into an immutable snapshot with three renderings:
`to_json()` for dashboards/CI, `to_markdown()` for an ops summary, and
`to_csv()` (one row per GPU, worst first) for spreadsheets/ticketing.
An empty monitor yields a well-formed empty report instead of raising,
and every rendering labels the data synthetic.

```python
from gpu_fleet_telemetry import (
    FleetConfig, FleetMonitor, SyntheticFleetGenerator, build_fleet_report,
)

generator = SyntheticFleetGenerator(
    FleetConfig(num_gpus=16, duration_min=180, seed=7))
monitor = FleetMonitor()
monitor.ingest_many(generator.generate(generator.plant_faults(4)).samples)

report = build_fleet_report(monitor)
print(report.drain_list)   # ('gpu-014', 'gpu-004', 'gpu-009', 'gpu-012')
print(report.to_markdown())
open("fleet-report.json", "w").write(report.to_json())
open("fleet.csv", "w").write(report.to_csv())
```

## Limitations

- **Synthetic only.** Fault shapes (linear thermal ramp, exponential ECC /
  NVLink growth, linear clock/utilization sag) are plausible caricatures,
  not fitted to field failure data. Real telemetry has correlated noise,
  workload phase changes, and failure modes this model doesn't have.
- **Thresholds are calibrated on the same generator** used for evaluation,
  so recall/precision here are an upper bound on what the same thresholds
  would do on unseen distributions. The 5-seed sweep varies fault placement
  and noise, not the fault model itself.
- One training job per node (8 peers); no multi-node job topology, no
  per-process attribution, no remediation actions — the monitor recommends
  drains, it does not execute them.
- Sampling is a fixed 1-minute cadence with no missing/out-of-order samples
  in the generator (the monitor does reject out-of-order input).

## License

MIT — see [LICENSE](LICENSE).
