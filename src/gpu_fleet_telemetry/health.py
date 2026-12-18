"""Per-GPU health score (0-100) and drain/maintenance recommendation.

The score is a transparent deduction model over the recent window plus any
active alerts -- every point lost maps to a named signal, so an operator can
see *why* a GPU is being drained (reason codes), not just that it scored low.
"""

from __future__ import annotations

from .detectors import DetectorConfig
from .models import (
    Alert,
    GpuHealth,
    ReasonCode,
    Recommendation,
    Severity,
    TelemetrySample,
)
from .stats import median


def score_gpu(
    window: list[TelemetrySample],
    active_alerts: list[Alert] | tuple[Alert, ...],
    cfg: DetectorConfig,
    peer_median_util_pct: float | None = None,
) -> GpuHealth:
    if not window:
        raise ValueError("cannot score a GPU with no samples")
    latest = window[-1]
    recent = [s for s in window if s.timestamp_min > latest.timestamp_min - 10.0]
    span = max(recent[-1].timestamp_min - recent[0].timestamp_min, 1.0) if recent else 1.0

    score = 100.0
    reasons: list[ReasonCode] = []

    def deduct(points: float, reason: ReasonCode | None = None) -> None:
        nonlocal score
        if points > 0:
            score -= points
            if reason is not None and reason not in reasons:
                reasons.append(reason)

    # Thermal headroom.
    deduct(min(25.0, max(0.0, latest.temperature_c - 75.0) * 2.5),
           ReasonCode.THERMAL_THROTTLE_RISK)
    if latest.throttled:
        deduct(20.0, ReasonCode.THERMAL_THROTTLE_RISK)

    # ECC: corrected rate erodes confidence; uncorrected is near-fatal.
    ecc_rate = sum(s.ecc_corrected_delta for s in recent) / span
    deduct(min(25.0, ecc_rate * 2.0), ReasonCode.ECC_CORRECTED_ESCALATION)
    if sum(s.ecc_uncorrected_delta for s in recent) > 0:
        deduct(35.0, ReasonCode.ECC_UNCORRECTED)

    # Clock deficit while busy.
    median_clock = median([s.sm_clock_mhz for s in recent]) if recent else latest.sm_clock_mhz
    deficit_pct = 100.0 * (cfg.nominal_sm_clock_mhz - median_clock) / cfg.nominal_sm_clock_mhz
    if median([s.utilization_pct for s in recent]) >= cfg.clock_min_util_pct:
        deduct(min(25.0, max(0.0, deficit_pct) * 1.2), ReasonCode.CLOCK_DROP)

    # Straggler gap vs peers.
    if peer_median_util_pct is not None:
        own_util = median([s.utilization_pct for s in recent])
        gap = peer_median_util_pct - own_util
        deduct(min(20.0, max(0.0, gap - 10.0) * 0.8), ReasonCode.STRAGGLER)

    # NVLink errors and Xid events.
    nvlink_rate = sum(s.nvlink_errors_delta for s in recent) / span
    deduct(min(20.0, nvlink_rate * 1.5), ReasonCode.NVLINK_ERROR_ESCALATION)
    if any(s.xid_codes for s in recent):
        deduct(25.0, ReasonCode.XID_EVENT)

    # Active alerts: one deduction per distinct reason, by worst severity.
    worst: dict[ReasonCode, Severity] = {}
    for alert in active_alerts:
        if alert.reason_code not in worst or alert.severity.rank > worst[alert.reason_code].rank:
            worst[alert.reason_code] = alert.severity
    for reason, severity in worst.items():
        deduct(18.0 if severity is Severity.CRITICAL else 8.0, reason)

    score = max(0.0, min(100.0, score))
    has_critical = any(s is Severity.CRITICAL for s in worst.values())
    immediate = (
        score < 40.0
        or ReasonCode.ECC_UNCORRECTED in worst
        or ReasonCode.XID_EVENT in worst
    )
    if immediate:
        recommendation = Recommendation.DRAIN_IMMEDIATELY
    elif score < 65.0 or has_critical:
        recommendation = Recommendation.DRAIN_AND_MAINTAIN
    elif score < 85.0 or worst:
        recommendation = Recommendation.WATCH
    else:
        recommendation = Recommendation.OK

    # Only surface reasons that actually cost points or raised an alert.
    return GpuHealth(
        gpu_id=latest.gpu_id,
        score=round(score, 1),
        recommendation=recommendation,
        reason_codes=tuple(reasons),
        active_alerts=tuple(active_alerts),
        last_timestamp_min=latest.timestamp_min,
    )
