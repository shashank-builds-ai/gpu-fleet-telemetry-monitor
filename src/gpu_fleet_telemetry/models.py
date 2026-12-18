"""Core data types for GPU fleet telemetry monitoring.

All telemetry handled by this package is synthetic.  The field names mirror
the counters a datacenter operator would read from a DCGM-style exporter
(temperature, power, clocks, ECC deltas, Xid codes, NVLink errors,
utilization), but no real GPU is ever queried.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class ReasonCode(StrEnum):
    """Machine-readable reason attached to every alert / recommendation."""

    THERMAL_THROTTLE_RISK = "THERMAL_THROTTLE_RISK"
    ECC_CORRECTED_ESCALATION = "ECC_CORRECTED_ESCALATION"
    ECC_UNCORRECTED = "ECC_UNCORRECTED"
    CLOCK_DROP = "CLOCK_DROP"
    STRAGGLER = "STRAGGLER"
    NVLINK_ERROR_ESCALATION = "NVLINK_ERROR_ESCALATION"
    XID_EVENT = "XID_EVENT"


class Severity(StrEnum):
    WARNING = "warning"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return 1 if self is Severity.WARNING else 2


class Recommendation(StrEnum):
    OK = "OK"
    WATCH = "WATCH"
    DRAIN_AND_MAINTAIN = "DRAIN_AND_MAINTAIN"
    DRAIN_IMMEDIATELY = "DRAIN_IMMEDIATELY"


class FaultKind(StrEnum):
    """Kinds of fault the synthetic generator can plant."""

    THERMAL = "thermal"
    ECC = "ecc"
    CLOCK_DROP = "clock_drop"
    STRAGGLER = "straggler"
    NVLINK = "nvlink"


# Which alert reason codes count as a detection of each planted fault kind.
EXPECTED_REASONS: dict[FaultKind, frozenset[ReasonCode]] = {
    FaultKind.THERMAL: frozenset({ReasonCode.THERMAL_THROTTLE_RISK}),
    FaultKind.ECC: frozenset(
        {ReasonCode.ECC_CORRECTED_ESCALATION, ReasonCode.ECC_UNCORRECTED}
    ),
    FaultKind.CLOCK_DROP: frozenset({ReasonCode.CLOCK_DROP}),
    FaultKind.STRAGGLER: frozenset({ReasonCode.STRAGGLER}),
    FaultKind.NVLINK: frozenset(
        {ReasonCode.NVLINK_ERROR_ESCALATION, ReasonCode.XID_EVENT}
    ),
}


@dataclass(frozen=True)
class TelemetrySample:
    """One telemetry reading for one GPU at one point in (simulated) time.

    Error counters are *deltas* since the previous sample for that GPU, which
    is how rate-based detectors want them; cumulative counters would force
    every consumer to diff first.
    """

    timestamp_min: float
    gpu_id: str
    node_id: str
    job_id: str | None
    temperature_c: float
    power_w: float
    power_cap_w: float
    sm_clock_mhz: float
    mem_clock_mhz: float
    utilization_pct: float
    ecc_corrected_delta: int = 0
    ecc_uncorrected_delta: int = 0
    nvlink_errors_delta: int = 0
    xid_codes: tuple[int, ...] = ()
    throttled: bool = False

    def __post_init__(self) -> None:
        if not self.gpu_id:
            raise ValueError("gpu_id must be non-empty")
        if not 0.0 <= self.utilization_pct <= 100.0:
            raise ValueError(f"utilization_pct out of range: {self.utilization_pct}")
        if self.power_w < 0 or self.power_cap_w <= 0:
            raise ValueError("power_w must be >= 0 and power_cap_w > 0")
        if self.sm_clock_mhz <= 0 or self.mem_clock_mhz <= 0:
            raise ValueError("clocks must be positive")
        if min(
            self.ecc_corrected_delta,
            self.ecc_uncorrected_delta,
            self.nvlink_errors_delta,
        ) < 0:
            raise ValueError("error deltas must be >= 0")
        if not -50.0 <= self.temperature_c <= 150.0:
            raise ValueError(f"temperature_c implausible: {self.temperature_c}")

    @property
    def power_headroom_pct(self) -> float:
        """Percent of the power cap still unused (negative if over cap)."""
        return 100.0 * (self.power_cap_w - self.power_w) / self.power_cap_w


@dataclass(frozen=True)
class Alert:
    timestamp_min: float
    gpu_id: str
    reason_code: ReasonCode
    severity: Severity
    message: str
    evidence: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PlantedFault:
    """Ground truth for one injected fault (evaluation only, never detected on).

    ``event_min`` is when the fault crosses its severe threshold: thermal
    throttling begins, uncorrected ECC appears, the clock deficit reaches
    ~22%, utilization collapses to straggler level, or NVLink errors reach
    link-failure rates.  Detection lead time is measured against it.
    """

    gpu_id: str
    kind: FaultKind
    start_min: float
    event_min: float

    def __post_init__(self) -> None:
        if self.event_min <= self.start_min:
            raise ValueError("event_min must be after start_min")


@dataclass(frozen=True)
class GpuHealth:
    gpu_id: str
    score: float  # 0 (dead) .. 100 (perfectly healthy)
    recommendation: Recommendation
    reason_codes: tuple[ReasonCode, ...]
    active_alerts: tuple[Alert, ...]
    last_timestamp_min: float | None

    @property
    def needs_drain(self) -> bool:
        return self.recommendation in (
            Recommendation.DRAIN_AND_MAINTAIN,
            Recommendation.DRAIN_IMMEDIATELY,
        )
