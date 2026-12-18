"""Command-line interface: ``gpu-fleet-monitor demo|evaluate``."""

from __future__ import annotations

import argparse
import json
import sys

from .evaluation import run_evaluation
from .generator import FleetConfig, SyntheticFleetGenerator
from .monitor import FleetMonitor


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", type=int, default=64)
    parser.add_argument("--duration-min", type=float, default=360.0)
    parser.add_argument("--faults", type=int, default=15)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-fleet-monitor",
        description="DCGM-style GPU fleet health monitoring on synthetic telemetry.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="run a synthetic fleet and show alerts + drain list")
    _add_common(demo)
    demo.add_argument("--top", type=int, default=10, help="worst GPUs to list")
    evaluate = sub.add_parser("evaluate", help="planted-fault evaluation metrics")
    _add_common(evaluate)
    evaluate.add_argument("--json", action="store_true", help="emit JSON")
    return parser


def _demo(args: argparse.Namespace) -> int:
    cfg = FleetConfig(num_gpus=args.gpus, duration_min=args.duration_min, seed=args.seed)
    generator = SyntheticFleetGenerator(cfg)
    dataset = generator.generate(generator.plant_faults(args.faults))
    monitor = FleetMonitor()
    monitor.ingest_many(dataset.samples)

    print("GPU fleet telemetry monitor -- SYNTHETIC telemetry, no real GPUs")
    print(
        f"{args.gpus} GPUs, {args.duration_min:.0f} simulated minutes, "
        f"{len(dataset.samples):,} samples, {len(dataset.faults)} planted faults "
        f"(seed {args.seed})"
    )
    print(f"\nAlerts ({len(monitor.alerts)} deduplicated episodes):")
    for alert in monitor.alerts:
        print(
            f"  t={alert.timestamp_min:6.1f}m {alert.gpu_id} "
            f"[{alert.severity.value:8s}] {alert.reason_code.value}: {alert.message}"
        )
    print(f"\nWorst {args.top} GPUs by health score:")
    for health in monitor.fleet_health()[: args.top]:
        reasons = ", ".join(r.value for r in health.reason_codes) or "-"
        print(
            f"  {health.gpu_id} score={health.score:5.1f} "
            f"{health.recommendation.value:20s} {reasons}"
        )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    result = run_evaluation(
        seed=args.seed,
        num_gpus=args.gpus,
        duration_min=args.duration_min,
        num_faults=args.faults,
    )
    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print("Planted-fault evaluation (synthetic fleet; not real GPU data)")
        for line in result.summary_lines():
            print(line)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _demo(args)
    return _evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
