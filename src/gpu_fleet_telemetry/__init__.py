"""GPU fleet telemetry monitor: DCGM-style health detection on synthetic data.

Original, stdlib-only Python.  Generates a seeded synthetic datacenter GPU
fleet (temperature, power, SM/memory clocks, ECC, Xid, NVLink, utilization),
detects thermal-throttling risk, ECC/NVLink error-rate escalation, clock
drops, and training-job stragglers, and scores each GPU's health with a
drain/maintenance recommendation and reason codes.
"""

from .detectors import DetectorConfig
from .evaluation import EvaluationResult, FaultOutcome, run_evaluation
from .generator import FleetConfig, FleetDataset, SyntheticFleetGenerator
from .health import score_gpu
from .models import (
    Alert,
    FaultKind,
    GpuHealth,
    PlantedFault,
    ReasonCode,
    Recommendation,
    Severity,
    TelemetrySample,
)
from .monitor import FleetMonitor
from .report import FleetReport, build_fleet_report

__version__ = "0.1.0"

__all__ = [
    "Alert",
    "DetectorConfig",
    "EvaluationResult",
    "FaultKind",
    "FaultOutcome",
    "FleetConfig",
    "FleetDataset",
    "FleetMonitor",
    "FleetReport",
    "build_fleet_report",
    "GpuHealth",
    "PlantedFault",
    "ReasonCode",
    "Recommendation",
    "Severity",
    "SyntheticFleetGenerator",
    "TelemetrySample",
    "run_evaluation",
    "score_gpu",
    "__version__",
]
