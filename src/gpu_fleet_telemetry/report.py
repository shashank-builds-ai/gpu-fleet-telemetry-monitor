"""Fleet health report: one snapshot, three export formats.

The monitor answers live queries (``fleet_health()``, ``drain_list()``,
``alerts``); operators and downstream tooling need a *document*: what the
fleet looked like at a point in time, which GPUs need draining and why,
and which alerts fired.  :func:`build_fleet_report` freezes that into a
:class:`FleetReport` with deterministic ordering and three renderings:

* ``to_dict()`` / ``to_json()`` -- machine-readable, for dashboards/CI.
* ``to_markdown()`` -- a human incident/ops summary with tables.
* ``to_csv()`` -- one row per GPU, for spreadsheets and ticketing imports.

Everything is derived from the monitor's current state; no new detection
logic lives here.  All telemetry behind a report is synthetic (see the
package docstring) and every rendering says so.
"""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .models import Recommendation, Severity

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .monitor import FleetMonitor

_SYNTHETIC_NOTE = "Synthetic telemetry only; no real GPU was queried."


@dataclass(frozen=True)
class FleetReport:
    """Immutable snapshot of fleet health + emitted alerts."""

    gpu_count: int
    mean_score: float | None  # None for an empty fleet
    worst_score: float | None
    recommendation_counts: dict[str, int]  # every Recommendation, zero-filled
    alert_counts_by_reason: dict[str, int]
    alert_counts_by_severity: dict[str, int]  # every Severity, zero-filled
    gpus: tuple[dict[str, Any], ...]  # worst health first
    drain_list: tuple[str, ...]  # gpu_ids needing drain, worst first
    alerts: tuple[dict[str, Any], ...]  # emission order

    @property
    def healthy(self) -> bool:
        """True when nothing needs draining and no critical alert fired."""
        return not self.drain_list and not self.alert_counts_by_severity.get(
            Severity.CRITICAL.value, 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "synthetic": True,
            "note": _SYNTHETIC_NOTE,
            "gpu_count": self.gpu_count,
            "mean_score": self.mean_score,
            "worst_score": self.worst_score,
            "healthy": self.healthy,
            "recommendation_counts": dict(self.recommendation_counts),
            "alert_counts_by_reason": dict(self.alert_counts_by_reason),
            "alert_counts_by_severity": dict(self.alert_counts_by_severity),
            "drain_list": list(self.drain_list),
            "gpus": [dict(g) for g in self.gpus],
            "alerts": [dict(a) for a in self.alerts],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_csv(self) -> str:
        """One row per GPU (worst first); header always present."""
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(
            ["gpu_id", "score", "recommendation", "reason_codes",
             "active_alerts", "last_timestamp_min"]
        )
        for gpu in self.gpus:
            writer.writerow(
                [
                    gpu["gpu_id"],
                    f"{gpu['score']:.1f}",
                    gpu["recommendation"],
                    ";".join(gpu["reason_codes"]),
                    gpu["active_alert_count"],
                    "" if gpu["last_timestamp_min"] is None
                    else gpu["last_timestamp_min"],
                ]
            )
        return buf.getvalue()

    def to_markdown(self) -> str:
        lines = [
            "# GPU fleet health report",
            "",
            f"> {_SYNTHETIC_NOTE}",
            "",
        ]
        if self.gpu_count == 0:
            lines.append("No GPUs have reported telemetry yet.")
            return "\n".join(lines) + "\n"
        lines += [
            f"- GPUs reporting: **{self.gpu_count}**",
            f"- Mean health score: **{self.mean_score:.1f}** / 100 "
            f"(worst {self.worst_score:.1f})",
            f"- Drain list: **{len(self.drain_list)}** GPU(s)"
            + (f" — {', '.join(self.drain_list)}" if self.drain_list else ""),
            "- Recommendations: "
            + ", ".join(
                f"{name}={count}"
                for name, count in self.recommendation_counts.items()
            ),
            f"- Alerts emitted: **{len(self.alerts)}** "
            f"({self.alert_counts_by_severity[Severity.CRITICAL.value]} critical, "
            f"{self.alert_counts_by_severity[Severity.WARNING.value]} warning)",
            "",
            "## GPUs needing attention (worst first)",
            "",
        ]
        attention = [
            g for g in self.gpus
            if g["recommendation"] != Recommendation.OK.value
        ]
        if not attention:
            lines.append("All GPUs are OK; nothing to drain or watch.")
        else:
            lines += [
                "| GPU | Score | Recommendation | Reasons |",
                "|---|---:|---|---|",
            ]
            for gpu in attention:
                reasons = ", ".join(gpu["reason_codes"]) or "—"
                lines.append(
                    f"| {gpu['gpu_id']} | {gpu['score']:.1f} | "
                    f"{gpu['recommendation']} | {reasons} |"
                )
        if self.alert_counts_by_reason:
            lines += ["", "## Alerts by reason", ""]
            for reason, count in sorted(
                self.alert_counts_by_reason.items(), key=lambda kv: (-kv[1], kv[0])
            ):
                lines.append(f"- `{reason}`: {count}")
        return "\n".join(lines) + "\n"


def build_fleet_report(monitor: "FleetMonitor") -> FleetReport:
    """Freeze ``monitor``'s current health, drain list, and alerts.

    An empty monitor (no samples ingested) yields a well-formed empty
    report rather than raising, so scheduled reporting never crashes on
    a fleet that has not started streaming.
    """
    health = monitor.fleet_health()  # worst first
    alerts = monitor.alerts
    recommendation_counts = {r.value: 0 for r in Recommendation}
    for entry in health:
        recommendation_counts[entry.recommendation.value] += 1
    severity_counts = {s.value: 0 for s in Severity}
    for alert in alerts:
        severity_counts[alert.severity.value] += 1
    scores = [h.score for h in health]
    return FleetReport(
        gpu_count=len(health),
        mean_score=sum(scores) / len(scores) if scores else None,
        worst_score=min(scores) if scores else None,
        recommendation_counts=recommendation_counts,
        alert_counts_by_reason=dict(
            sorted(Counter(a.reason_code.value for a in alerts).items())
        ),
        alert_counts_by_severity=severity_counts,
        gpus=tuple(
            {
                "gpu_id": h.gpu_id,
                "score": h.score,
                "recommendation": h.recommendation.value,
                "reason_codes": [r.value for r in h.reason_codes],
                "active_alert_count": len(h.active_alerts),
                "last_timestamp_min": h.last_timestamp_min,
            }
            for h in health
        ),
        drain_list=tuple(h.gpu_id for h in health if h.needs_drain),
        alerts=tuple(
            {
                "timestamp_min": a.timestamp_min,
                "gpu_id": a.gpu_id,
                "reason_code": a.reason_code.value,
                "severity": a.severity.value,
                "message": a.message,
                "evidence": dict(a.evidence),
            }
            for a in alerts
        ),
    )
