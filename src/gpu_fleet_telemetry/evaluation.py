"""Evaluation on a synthetic fleet with planted faults.

Metrics, all measured against generator ground truth:

* **Detection recall before event** -- fraction of planted faults whose
  first matching alert fired before the severe event (throttle / uncorrected
  ECC / deep clock deficit / straggler collapse / NVLink failure rates).
* **Detection lead time** -- ``event_min - first_alert_min`` for faults
  detected before their event (mean / median / min / max, overall and by
  fault kind).
* **False-alert rate** -- deduplicated alert episodes on never-faulty GPUs
  per 100 healthy GPU-hours.
* **Alert precision** -- episodes on a faulty GPU at/after its fault start,
  over all episodes.
* **Drain accuracy at end of window** -- faulty GPUs recommended for drain,
  and healthy GPUs incorrectly recommended for drain.

These numbers describe this synthetic simulation only; they are not
measurements of any real GPU fleet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .detectors import DetectorConfig
from .generator import FleetConfig, SyntheticFleetGenerator
from .models import EXPECTED_REASONS, FaultKind
from .monitor import FleetMonitor
from .stats import mean, median


@dataclass(frozen=True)
class FaultOutcome:
    gpu_id: str
    kind: FaultKind
    start_min: float
    event_min: float
    first_alert_min: float | None
    lead_time_min: float | None  # > 0 means detected before the event

    @property
    def detected_before_event(self) -> bool:
        return self.lead_time_min is not None and self.lead_time_min > 0


@dataclass(frozen=True)
class EvaluationResult:
    seed: int
    num_gpus: int
    duration_min: float
    num_samples: int
    outcomes: tuple[FaultOutcome, ...]
    total_alert_episodes: int
    false_alert_episodes: int
    healthy_gpu_hours: float
    faulty_drained: int
    healthy_drained: int
    lead_by_kind: dict[str, float] = field(default_factory=dict)

    @property
    def num_faults(self) -> int:
        return len(self.outcomes)

    @property
    def detected_before_event(self) -> int:
        return sum(1 for o in self.outcomes if o.detected_before_event)

    @property
    def recall_before_event(self) -> float:
        return self.detected_before_event / self.num_faults if self.num_faults else 0.0

    @property
    def lead_times(self) -> list[float]:
        return [
            o.lead_time_min
            for o in self.outcomes
            if o.lead_time_min is not None and o.lead_time_min > 0
        ]

    @property
    def mean_lead_min(self) -> float:
        return mean(self.lead_times) if self.lead_times else 0.0

    @property
    def median_lead_min(self) -> float:
        return median(self.lead_times) if self.lead_times else 0.0

    @property
    def min_lead_min(self) -> float:
        return min(self.lead_times) if self.lead_times else 0.0

    @property
    def max_lead_min(self) -> float:
        return max(self.lead_times) if self.lead_times else 0.0

    @property
    def false_alerts_per_100_gpu_hours(self) -> float:
        if self.healthy_gpu_hours <= 0:
            return 0.0
        return 100.0 * self.false_alert_episodes / self.healthy_gpu_hours

    @property
    def alert_precision(self) -> float:
        if self.total_alert_episodes == 0:
            return 0.0
        true_episodes = self.total_alert_episodes - self.false_alert_episodes
        return true_episodes / self.total_alert_episodes

    def as_dict(self) -> dict:
        return {
            "seed": self.seed,
            "num_gpus": self.num_gpus,
            "duration_min": self.duration_min,
            "num_samples": self.num_samples,
            "num_faults": self.num_faults,
            "detected_before_event": self.detected_before_event,
            "recall_before_event": round(self.recall_before_event, 4),
            "mean_lead_min": round(self.mean_lead_min, 2),
            "median_lead_min": round(self.median_lead_min, 2),
            "min_lead_min": round(self.min_lead_min, 2),
            "max_lead_min": round(self.max_lead_min, 2),
            "lead_by_kind_mean_min": {
                k: round(v, 2) for k, v in sorted(self.lead_by_kind.items())
            },
            "total_alert_episodes": self.total_alert_episodes,
            "false_alert_episodes": self.false_alert_episodes,
            "healthy_gpu_hours": round(self.healthy_gpu_hours, 1),
            "false_alerts_per_100_gpu_hours": round(
                self.false_alerts_per_100_gpu_hours, 3
            ),
            "alert_precision": round(self.alert_precision, 4),
            "faulty_drained": self.faulty_drained,
            "healthy_drained": self.healthy_drained,
        }

    def summary_lines(self) -> list[str]:
        lines = [
            f"Synthetic fleet: {self.num_gpus} GPUs x {self.duration_min:.0f} min "
            f"= {self.num_samples:,} samples, {self.num_faults} planted faults "
            f"(seed {self.seed})",
            f"Detected before severe event: {self.detected_before_event}/"
            f"{self.num_faults} ({self.recall_before_event:.0%})",
            f"Detection lead time: mean {self.mean_lead_min:.1f} min, "
            f"median {self.median_lead_min:.1f} min, "
            f"range {self.min_lead_min:.1f}-{self.max_lead_min:.1f} min",
        ]
        for kind, lead in sorted(self.lead_by_kind.items()):
            lines.append(f"  mean lead [{kind}]: {lead:.1f} min")
        lines += [
            f"Alert episodes: {self.total_alert_episodes} total, "
            f"{self.false_alert_episodes} false "
            f"({self.false_alerts_per_100_gpu_hours:.2f} per 100 healthy GPU-hours), "
            f"precision {self.alert_precision:.1%}",
            f"Drain list at end: {self.faulty_drained}/{self.num_faults} faulty GPUs, "
            f"{self.healthy_drained} healthy GPUs incorrectly flagged",
        ]
        return lines


def run_evaluation(
    seed: int = 42,
    num_gpus: int = 64,
    duration_min: float = 360.0,
    num_faults: int = 15,
    detector_config: DetectorConfig | None = None,
) -> EvaluationResult:
    fleet_cfg = FleetConfig(num_gpus=num_gpus, duration_min=duration_min, seed=seed)
    generator = SyntheticFleetGenerator(fleet_cfg)
    dataset = generator.generate(generator.plant_faults(num_faults))

    monitor = FleetMonitor(detector_config)
    monitor.ingest_many(dataset.samples)
    alerts = monitor.alerts

    outcomes: list[FaultOutcome] = []
    for fault in dataset.faults:
        matching = [
            a.timestamp_min
            for a in alerts
            if a.gpu_id == fault.gpu_id
            and a.reason_code in EXPECTED_REASONS[fault.kind]
            and a.timestamp_min >= fault.start_min
        ]
        first = min(matching) if matching else None
        outcomes.append(
            FaultOutcome(
                gpu_id=fault.gpu_id,
                kind=fault.kind,
                start_min=fault.start_min,
                event_min=fault.event_min,
                first_alert_min=first,
                lead_time_min=(fault.event_min - first) if first is not None else None,
            )
        )

    fault_start = {f.gpu_id: f.start_min for f in dataset.faults}
    false_episodes = sum(
        1
        for a in alerts
        if a.gpu_id not in fault_start or a.timestamp_min < fault_start[a.gpu_id]
    )
    healthy_gpu_hours = len(dataset.healthy_gpu_ids) * duration_min / 60.0

    health = {h.gpu_id: h for h in monitor.fleet_health()}
    faulty_drained = sum(1 for f in dataset.faults if health[f.gpu_id].needs_drain)
    healthy_drained = sum(
        1 for gpu_id in dataset.healthy_gpu_ids if health[gpu_id].needs_drain
    )

    lead_by_kind: dict[str, float] = {}
    for kind in FaultKind:
        leads = [
            o.lead_time_min
            for o in outcomes
            if o.kind is kind and o.lead_time_min is not None and o.lead_time_min > 0
        ]
        if leads:
            lead_by_kind[kind.value] = mean(leads)

    return EvaluationResult(
        seed=seed,
        num_gpus=num_gpus,
        duration_min=duration_min,
        num_samples=len(dataset.samples),
        outcomes=tuple(outcomes),
        total_alert_episodes=len(alerts),
        false_alert_episodes=false_episodes,
        healthy_gpu_hours=healthy_gpu_hours,
        faulty_drained=faulty_drained,
        healthy_drained=healthy_drained,
        lead_by_kind=lead_by_kind,
    )
