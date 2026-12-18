"""Planted-fault evaluation across several seeds.

Run from the repo root after ``pip install -e .`` (or with PYTHONPATH=src):
    python examples/evaluate_fleet.py
"""

from gpu_fleet_telemetry import run_evaluation


def main() -> None:
    print("Planted-fault evaluation on synthetic fleets (not real GPU data)\n")
    for seed in (42, 7, 123):
        result = run_evaluation(seed=seed)
        for line in result.summary_lines():
            print(line)
        print()


if __name__ == "__main__":
    main()
