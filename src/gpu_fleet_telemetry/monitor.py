"""Streaming fleet monitor: ingest samples, emit deduplicated alerts.

State per GPU is a bounded recent window (default 90 simulated minutes --
enough for the longest detector baseline).  Alerts are deduplicated with a
cooldown per (GPU, reason code); a severity escalation warning -> critical
bypasses the cooldown so operators hear about worsening faults immediately.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from . import detectors
from .detectors import DetectorConfig
from .health import score_gpu
from .models import Alert, GpuHealth, ReasonCode, Severity, TelemetrySample
from .stats import median


class FleetMonitor:
    def __init__(
        self,
        config: DetectorConfig | None = None,
        *,
        cooldown_min: float = 60.0,
        window_min: float = 90.0,
    ) -> None:
        if cooldown_min < 0 or window_min <= 0:
            raise ValueError("cooldown_min must be >= 0 and window_min > 0")
        self.config = config or DetectorConfig()
        self.cooldown_min = cooldown_min
        self.window_min = window_min
        self._windows: dict[str, deque[TelemetrySample]] = {}
        self._latest: dict[str, TelemetrySample] = {}
        self._job_members: dict[str, set[str]] = {}
        self._alerts: list[Alert] = []
        self._last_emitted: dict[tuple[str, ReasonCode], tuple[float, Severity]] = {}
        self._active: dict[str, dict[ReasonCode, Alert]] = {}

    # -- ingestion ------------------------------------------------------------

    def ingest(self, sample: TelemetrySample) -> list[Alert]:
        """Ingest one sample; return alerts newly emitted because of it."""
        window = self._windows.setdefault(sample.gpu_id, deque())
        if window and sample.timestamp_min < window[-1].timestamp_min:
            raise ValueError(
                f"out-of-order sample for {sample.gpu_id}: "
                f"{sample.timestamp_min} < {window[-1].timestamp_min}"
            )
        window.append(sample)
        cutoff = sample.timestamp_min - self.window_min
        while window and window[0].timestamp_min <= cutoff:
            window.popleft()
        self._latest[sample.gpu_id] = sample
        if sample.job_id is not None:
            self._job_members.setdefault(sample.job_id, set()).add(sample.gpu_id)

        samples = list(window)
        peer_util = self._peer_median_util(sample)
        candidates = [
            detectors.detect_thermal_throttle_risk(samples, self.config),
            detectors.detect_ecc_escalation(samples, self.config),
            detectors.detect_clock_drop(samples, self.config),
            detectors.detect_straggler(samples, self.config, peer_util),
            detectors.detect_nvlink_escalation(samples, self.config),
            detectors.detect_xid(samples, self.config),
        ]
        emitted: list[Alert] = []
        active = self._active.setdefault(sample.gpu_id, {})
        for alert in candidates:
            if alert is None:
                continue
            previous = active.get(alert.reason_code)
            if previous is None or alert.severity.rank >= previous.severity.rank:
                active[alert.reason_code] = alert
            if self._should_emit(alert):
                self._last_emitted[(alert.gpu_id, alert.reason_code)] = (
                    alert.timestamp_min,
                    alert.severity,
                )
                self._alerts.append(alert)
                emitted.append(alert)
        return emitted

    def ingest_many(self, samples: Iterable[TelemetrySample]) -> list[Alert]:
        emitted: list[Alert] = []
        for sample in samples:
            emitted.extend(self.ingest(sample))
        return emitted

    def _should_emit(self, alert: Alert) -> bool:
        last = self._last_emitted.get((alert.gpu_id, alert.reason_code))
        if last is None:
            return True
        last_time, last_severity = last
        if alert.severity.rank > last_severity.rank:
            return True  # escalation always pages
        return alert.timestamp_min - last_time >= self.cooldown_min

    def _peer_median_util(self, sample: TelemetrySample) -> float | None:
        if sample.job_id is None:
            return None
        peers = [
            self._latest[gpu_id].utilization_pct
            for gpu_id in self._job_members.get(sample.job_id, ())
            if gpu_id != sample.gpu_id
            and gpu_id in self._latest
            and abs(self._latest[gpu_id].timestamp_min - sample.timestamp_min) <= 2.0
        ]
        if len(peers) < 2:
            return None
        return median(peers)

    # -- queries ----------------------------------------------------------------

    @property
    def alerts(self) -> tuple[Alert, ...]:
        return tuple(self._alerts)

    @property
    def gpu_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._windows))

    def health(self, gpu_id: str) -> GpuHealth:
        if gpu_id not in self._windows or not self._windows[gpu_id]:
            raise KeyError(f"no samples for {gpu_id}")
        latest = self._latest[gpu_id]
        return score_gpu(
            list(self._windows[gpu_id]),
            list(self._active.get(gpu_id, {}).values()),
            self.config,
            peer_median_util_pct=self._peer_median_util(latest),
        )

    def fleet_health(self) -> list[GpuHealth]:
        """All GPUs, worst health first."""
        return sorted(
            (self.health(gpu_id) for gpu_id in self.gpu_ids),
            key=lambda h: (h.score, h.gpu_id),
        )

    def drain_list(self) -> list[GpuHealth]:
        return [h for h in self.fleet_health() if h.needs_drain]
