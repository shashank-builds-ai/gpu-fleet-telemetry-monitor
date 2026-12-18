"""Quickstart: synthetic fleet -> alerts -> drain list.

Run from the repo root after ``pip install -e .`` (or with PYTHONPATH=src):
    python examples/quickstart.py
"""

from gpu_fleet_telemetry import FleetConfig, FleetMonitor, SyntheticFleetGenerator


def main() -> None:
    config = FleetConfig(num_gpus=32, duration_min=240, seed=7)
    generator = SyntheticFleetGenerator(config)
    dataset = generator.generate(generator.plant_faults(10))

    monitor = FleetMonitor()
    alerts = monitor.ingest_many(dataset.samples)

    print("Synthetic fleet (no real GPUs): 32 GPUs, 240 min, 10 planted faults")
    print(f"{len(alerts)} deduplicated alert episodes:")
    for alert in alerts:
        print(
            f"  t={alert.timestamp_min:6.1f}m {alert.gpu_id} "
            f"[{alert.severity.value}] {alert.reason_code.value}: {alert.message}"
        )

    print("\nDrain / maintenance list:")
    for health in monitor.drain_list():
        reasons = ", ".join(r.value for r in health.reason_codes)
        print(f"  {health.gpu_id} score={health.score:.1f} {health.recommendation.value} ({reasons})")


if __name__ == "__main__":
    main()
