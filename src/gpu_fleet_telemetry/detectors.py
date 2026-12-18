"""Fault detectors over a single GPU's recent telemetry window.

Each detector is a pure function: given the GPU's samples (oldest first,
ending at "now") it returns an :class:`Alert` or ``None``.  Detectors use
sustained-window statistics (regression slope, windowed rates, medians) so a
single noisy sample cannot fire an alert.  None of them read ground truth;
the thermal detector in particular predicts throttling from temperature
slope and power headroom *before* the ``throttled`` flag is set.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Alert, ReasonCode, Severity, TelemetrySample
from .stats import linear_slope, median


@dataclass(frozen=True)
class DetectorConfig:
    nominal_sm_clock_mhz: float = 1830.0
    throttle_temp_c: float = 83.0
    # Thermal throttling prediction.
    thermal_window_min: float = 12.0
    thermal_min_samples: int = 8
    thermal_slope_c_per_min: float = 0.22
    thermal_min_temp_c: float = 73.0
    thermal_max_projected_min: float = 45.0
    thermal_max_headroom_pct: float = 20.0
    # ECC / NVLink rate escalation (recent window vs preceding baseline).
    rate_recent_min: float = 10.0
    rate_baseline_min: float = 30.0
    ecc_min_rate_per_min: float = 3.0
    nvlink_min_rate_per_min: float = 3.0
    # Recent-vs-baseline ratio gate.  Kept at 3x: an exponentially growing
    # fault also inflates the trailing baseline window, so a 5x gate would
    # miss exactly the escalations this detector exists to catch, while the
    # absolute rate floor (>=3/min vs ~0.25/min healthy) already excludes
    # healthy noise.
    rate_min_ratio: float = 3.0
    # Clock drop.
    clock_window_samples: int = 8
    clock_min_deficit_pct: float = 8.0
    clock_critical_deficit_pct: float = 18.0
    clock_min_util_pct: float = 70.0
    # Straggler vs job peers.
    straggler_window_samples: int = 8
    straggler_min_gap_pct: float = 18.0
    straggler_max_own_util_pct: float = 75.0
    straggler_min_peer_util_pct: float = 80.0


def _recent(window: list[TelemetrySample], minutes: float) -> list[TelemetrySample]:
    if not window:
        return []
    cutoff = window[-1].timestamp_min - minutes
    return [s for s in window if s.timestamp_min > cutoff]


def detect_thermal_throttle_risk(
    window: list[TelemetrySample], cfg: DetectorConfig
) -> Alert | None:
    """Predict throttling from temperature slope + low power headroom."""
    recent = _recent(window, cfg.thermal_window_min)
    if len(recent) < cfg.thermal_min_samples:
        return None
    latest = recent[-1]
    slope = linear_slope(
        [s.timestamp_min for s in recent], [s.temperature_c for s in recent]
    )
    if slope < cfg.thermal_slope_c_per_min:
        return None
    if latest.temperature_c < cfg.thermal_min_temp_c:
        return None
    if latest.power_headroom_pct > cfg.thermal_max_headroom_pct:
        return None
    projected_min = (cfg.throttle_temp_c - latest.temperature_c) / slope
    if projected_min > cfg.thermal_max_projected_min:
        return None
    critical = latest.temperature_c >= 80.0 or projected_min <= 10.0 or latest.throttled
    return Alert(
        timestamp_min=latest.timestamp_min,
        gpu_id=latest.gpu_id,
        reason_code=ReasonCode.THERMAL_THROTTLE_RISK,
        severity=Severity.CRITICAL if critical else Severity.WARNING,
        message=(
            f"temperature rising {slope:.2f} C/min at {latest.temperature_c:.1f} C; "
            f"throttle point projected in {max(projected_min, 0.0):.0f} min"
        ),
        evidence={
            "temp_c": latest.temperature_c,
            "slope_c_per_min": round(slope, 3),
            "projected_min_to_throttle": round(max(projected_min, 0.0), 1),
            "power_headroom_pct": round(latest.power_headroom_pct, 1),
        },
    )


def _rate_escalation(
    window: list[TelemetrySample],
    cfg: DetectorConfig,
    *,
    attr: str,
    min_rate: float,
) -> tuple[float, float, float] | None:
    """(recent_rate, baseline_rate, ratio) if the rate has escalated."""
    if not window:
        return None
    now = window[-1].timestamp_min
    recent = [s for s in window if s.timestamp_min > now - cfg.rate_recent_min]
    baseline = [
        s
        for s in window
        if now - cfg.rate_recent_min - cfg.rate_baseline_min
        < s.timestamp_min
        <= now - cfg.rate_recent_min
    ]
    if len(recent) < 5 or len(baseline) < 10:
        return None
    recent_span = max(recent[-1].timestamp_min - recent[0].timestamp_min, 1.0)
    baseline_span = max(baseline[-1].timestamp_min - baseline[0].timestamp_min, 1.0)
    recent_rate = sum(getattr(s, attr) for s in recent) / recent_span
    baseline_rate = sum(getattr(s, attr) for s in baseline) / baseline_span
    ratio = recent_rate / max(baseline_rate, 0.2)
    if recent_rate >= min_rate and ratio >= cfg.rate_min_ratio:
        return recent_rate, baseline_rate, ratio
    return None


def detect_ecc_escalation(
    window: list[TelemetrySample], cfg: DetectorConfig
) -> Alert | None:
    """Corrected-ECC rate escalation, or any uncorrected ECC (critical)."""
    if not window:
        return None
    latest = window[-1]
    recent = _recent(window, cfg.rate_recent_min)
    uncorrected = sum(s.ecc_uncorrected_delta for s in recent)
    if uncorrected > 0:
        return Alert(
            timestamp_min=latest.timestamp_min,
            gpu_id=latest.gpu_id,
            reason_code=ReasonCode.ECC_UNCORRECTED,
            severity=Severity.CRITICAL,
            message=f"{uncorrected} uncorrected ECC error(s) in last "
            f"{cfg.rate_recent_min:.0f} min",
            evidence={"uncorrected_ecc_recent": float(uncorrected)},
        )
    result = _rate_escalation(
        window, cfg, attr="ecc_corrected_delta", min_rate=cfg.ecc_min_rate_per_min
    )
    if result is None:
        return None
    recent_rate, baseline_rate, ratio = result
    return Alert(
        timestamp_min=latest.timestamp_min,
        gpu_id=latest.gpu_id,
        reason_code=ReasonCode.ECC_CORRECTED_ESCALATION,
        severity=Severity.CRITICAL if recent_rate >= 15.0 else Severity.WARNING,
        message=(
            f"corrected ECC rate {recent_rate:.1f}/min vs baseline "
            f"{baseline_rate:.2f}/min ({ratio:.0f}x)"
        ),
        evidence={
            "ecc_corrected_rate_per_min": round(recent_rate, 2),
            "baseline_rate_per_min": round(baseline_rate, 3),
            "ratio": round(ratio, 1),
        },
    )


def detect_clock_drop(
    window: list[TelemetrySample], cfg: DetectorConfig
) -> Alert | None:
    """Sustained SM-clock deficit vs nominal while the GPU is busy."""
    recent = window[-cfg.clock_window_samples :]
    if len(recent) < cfg.clock_window_samples:
        return None
    latest = recent[-1]
    median_clock = median([s.sm_clock_mhz for s in recent])
    median_util = median([s.utilization_pct for s in recent])
    deficit_pct = 100.0 * (cfg.nominal_sm_clock_mhz - median_clock) / cfg.nominal_sm_clock_mhz
    if deficit_pct < cfg.clock_min_deficit_pct or median_util < cfg.clock_min_util_pct:
        return None
    return Alert(
        timestamp_min=latest.timestamp_min,
        gpu_id=latest.gpu_id,
        reason_code=ReasonCode.CLOCK_DROP,
        severity=(
            Severity.CRITICAL
            if deficit_pct >= cfg.clock_critical_deficit_pct
            else Severity.WARNING
        ),
        message=(
            f"SM clock {median_clock:.0f} MHz is {deficit_pct:.1f}% below nominal "
            f"{cfg.nominal_sm_clock_mhz:.0f} MHz at {median_util:.0f}% utilization"
        ),
        evidence={
            "median_sm_clock_mhz": round(median_clock, 1),
            "deficit_pct": round(deficit_pct, 2),
            "median_util_pct": round(median_util, 1),
        },
    )


def detect_straggler(
    window: list[TelemetrySample],
    cfg: DetectorConfig,
    peer_median_util_pct: float | None,
) -> Alert | None:
    """Utilization sagging far below the GPU's training-job peers."""
    if peer_median_util_pct is None:
        return None
    recent = window[-cfg.straggler_window_samples :]
    if len(recent) < cfg.straggler_window_samples:
        return None
    latest = recent[-1]
    own_util = median([s.utilization_pct for s in recent])
    gap = peer_median_util_pct - own_util
    if (
        gap < cfg.straggler_min_gap_pct
        or own_util > cfg.straggler_max_own_util_pct
        or peer_median_util_pct < cfg.straggler_min_peer_util_pct
    ):
        return None
    return Alert(
        timestamp_min=latest.timestamp_min,
        gpu_id=latest.gpu_id,
        reason_code=ReasonCode.STRAGGLER,
        severity=Severity.CRITICAL if gap >= 35.0 else Severity.WARNING,
        message=(
            f"utilization {own_util:.0f}% vs job-peer median "
            f"{peer_median_util_pct:.0f}% (gap {gap:.0f} pts)"
        ),
        evidence={
            "own_util_pct": round(own_util, 1),
            "peer_median_util_pct": round(peer_median_util_pct, 1),
            "gap_pct": round(gap, 1),
        },
    )


def detect_nvlink_escalation(
    window: list[TelemetrySample], cfg: DetectorConfig
) -> Alert | None:
    result = _rate_escalation(
        window, cfg, attr="nvlink_errors_delta", min_rate=cfg.nvlink_min_rate_per_min
    )
    if result is None or not window:
        return None
    recent_rate, baseline_rate, ratio = result
    latest = window[-1]
    return Alert(
        timestamp_min=latest.timestamp_min,
        gpu_id=latest.gpu_id,
        reason_code=ReasonCode.NVLINK_ERROR_ESCALATION,
        severity=Severity.CRITICAL if recent_rate >= 15.0 else Severity.WARNING,
        message=(
            f"NVLink error rate {recent_rate:.1f}/min vs baseline "
            f"{baseline_rate:.2f}/min ({ratio:.0f}x)"
        ),
        evidence={
            "nvlink_rate_per_min": round(recent_rate, 2),
            "baseline_rate_per_min": round(baseline_rate, 3),
            "ratio": round(ratio, 1),
        },
    )


def detect_xid(window: list[TelemetrySample], cfg: DetectorConfig) -> Alert | None:
    """Any Xid event in the recent window is critical (e.g. 74 NVLink,
    79 GPU fallen off bus, 94/95 ECC)."""
    recent = _recent(window, cfg.rate_recent_min)
    codes = [code for s in recent for code in s.xid_codes]
    if not codes or not window:
        return None
    latest = window[-1]
    return Alert(
        timestamp_min=latest.timestamp_min,
        gpu_id=latest.gpu_id,
        reason_code=ReasonCode.XID_EVENT,
        severity=Severity.CRITICAL,
        message=f"Xid event(s) {sorted(set(codes))} in last {cfg.rate_recent_min:.0f} min",
        evidence={"xid_count_recent": float(len(codes)), "xid_code": float(codes[-1])},
    )
