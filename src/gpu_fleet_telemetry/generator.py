"""Seeded synthetic GPU-fleet telemetry generator with planted faults.

The generator models a fleet of training GPUs sampled once per simulated
minute.  Healthy GPUs idle around a per-GPU baseline (temperature, power,
clocks, utilization) with Gaussian noise, a slow thermal sine, and rare
corrected-ECC / NVLink blips.  A planted fault progressively degrades one
GPU from ``start_min`` until it crosses a severe threshold at ``event_min``
(throttling, uncorrected ECC, deep clock deficit, straggler utilization, or
NVLink link-failure error rates) and stays degraded afterwards.

Everything is synthetic and reproducible from the seed.  Nominal values
(1830 MHz SM clock, 700 W cap, 83 C throttle point) are H100-class
*illustrative* constants, not measurements of any real device.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .models import FaultKind, PlantedFault, TelemetrySample

# Minutes from fault start until the severe event, per kind.
FAULT_DURATION_MIN: dict[FaultKind, float] = {
    FaultKind.THERMAL: 45.0,
    FaultKind.ECC: 60.0,
    FaultKind.CLOCK_DROP: 30.0,
    FaultKind.STRAGGLER: 40.0,
    FaultKind.NVLINK: 50.0,
}


@dataclass(frozen=True)
class FleetConfig:
    num_gpus: int = 64
    gpus_per_node: int = 8
    duration_min: float = 360.0
    sample_interval_min: float = 1.0
    seed: int = 42
    nominal_sm_clock_mhz: float = 1830.0
    nominal_mem_clock_mhz: float = 2619.0
    power_cap_w: float = 700.0
    throttle_temp_c: float = 83.0

    def __post_init__(self) -> None:
        if self.num_gpus <= 0 or self.gpus_per_node <= 0:
            raise ValueError("num_gpus and gpus_per_node must be positive")
        if self.duration_min <= 0 or self.sample_interval_min <= 0:
            raise ValueError("duration and sample interval must be positive")
        if self.sample_interval_min > self.duration_min:
            raise ValueError("sample interval exceeds duration")

    @property
    def num_nodes(self) -> int:
        return math.ceil(self.num_gpus / self.gpus_per_node)

    def gpu_id(self, index: int) -> str:
        return f"gpu-{index:03d}"

    def node_id(self, index: int) -> str:
        return f"node-{index // self.gpus_per_node:02d}"

    def job_id(self, index: int) -> str:
        # One training job per node: the 8 GPUs on a node are peers.
        return f"job-{index // self.gpus_per_node:02d}"


@dataclass(frozen=True)
class FleetDataset:
    samples: tuple[TelemetrySample, ...]  # sorted by (timestamp, gpu)
    faults: tuple[PlantedFault, ...]
    config: FleetConfig

    @property
    def healthy_gpu_ids(self) -> frozenset[str]:
        faulty = {f.gpu_id for f in self.faults}
        return frozenset(
            self.config.gpu_id(i)
            for i in range(self.config.num_gpus)
            if self.config.gpu_id(i) not in faulty
        )


def _poisson(rng: random.Random, lam: float) -> int:
    """Poisson draw: Knuth for small lambda, normal approximation above 30."""
    if lam <= 0:
        return 0
    if lam > 30.0:
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    limit = math.exp(-lam)
    count = 0
    product = 1.0
    while True:
        product *= rng.random()
        if product <= limit:
            return count
        count += 1


@dataclass
class _GpuBaseline:
    temp_offset_c: float
    util_base_pct: float
    power_base_w: float
    phase: float  # slow thermal sine phase


class SyntheticFleetGenerator:
    def __init__(self, config: FleetConfig | None = None) -> None:
        self.config = config or FleetConfig()

    def plant_faults(self, num_faults: int) -> tuple[PlantedFault, ...]:
        """Deterministically choose fault GPUs/kinds/start times from the seed.

        Kinds cycle evenly (so ``num_faults=15`` plants 3 of each kind),
        GPUs are sampled without replacement, and start times are staggered
        so every event lands inside the simulated window.
        """
        cfg = self.config
        if num_faults < 0:
            raise ValueError("num_faults must be >= 0")
        if num_faults > cfg.num_gpus:
            raise ValueError("cannot plant more faults than GPUs")
        rng = random.Random(cfg.seed ^ 0xFA017)
        gpu_indexes = rng.sample(range(cfg.num_gpus), num_faults)
        kinds = list(FaultKind)
        faults = []
        for i, gpu_index in enumerate(gpu_indexes):
            kind = kinds[i % len(kinds)]
            duration = FAULT_DURATION_MIN[kind]
            latest_start = cfg.duration_min - duration - 30.0
            if latest_start <= 45.0:
                raise ValueError("duration_min too short to plant faults")
            start = rng.uniform(45.0, latest_start)
            faults.append(
                PlantedFault(
                    gpu_id=cfg.gpu_id(gpu_index),
                    kind=kind,
                    start_min=round(start, 1),
                    event_min=round(start + duration, 1),
                )
            )
        return tuple(sorted(faults, key=lambda f: f.start_min))

    def generate(
        self, faults: tuple[PlantedFault, ...] | None = None
    ) -> FleetDataset:
        cfg = self.config
        if faults is None:
            faults = self.plant_faults(min(15, cfg.num_gpus))
        seen: set[str] = set()
        for fault in faults:
            if fault.gpu_id in seen:
                raise ValueError(f"multiple faults planted on {fault.gpu_id}")
            seen.add(fault.gpu_id)
            if fault.event_min > cfg.duration_min:
                raise ValueError(f"fault event past end of window: {fault}")

        rng = random.Random(cfg.seed)
        baselines = [
            _GpuBaseline(
                temp_offset_c=rng.uniform(-4.0, 4.0),
                util_base_pct=rng.uniform(88.0, 96.0),
                power_base_w=rng.uniform(560.0, 640.0),
                phase=rng.uniform(0.0, 2.0 * math.pi),
            )
            for _ in range(cfg.num_gpus)
        ]
        fault_by_gpu = {f.gpu_id: f for f in faults}

        samples: list[TelemetrySample] = []
        steps = int(round(cfg.duration_min / cfg.sample_interval_min))
        for step in range(steps + 1):
            t = step * cfg.sample_interval_min
            for index in range(cfg.num_gpus):
                samples.append(
                    self._sample(rng, index, baselines[index], t,
                                 fault_by_gpu.get(cfg.gpu_id(index)))
                )
        samples.sort(key=lambda s: (s.timestamp_min, s.gpu_id))
        return FleetDataset(samples=tuple(samples), faults=tuple(faults), config=cfg)

    # -- per-sample synthesis -------------------------------------------------

    def _sample(
        self,
        rng: random.Random,
        index: int,
        base: _GpuBaseline,
        t: float,
        fault: PlantedFault | None,
    ) -> TelemetrySample:
        cfg = self.config
        # Healthy baseline.
        util = min(99.0, max(70.0, rng.gauss(base.util_base_pct, 2.5)))
        temp = (
            67.0
            + base.temp_offset_c
            + 1.5 * math.sin(2.0 * math.pi * t / 240.0 + base.phase)
            + rng.gauss(0.0, 0.6)
        )
        power = base.power_base_w + (util - 92.0) * 4.0 + rng.gauss(0.0, 12.0)
        sm_clock = cfg.nominal_sm_clock_mhz + rng.gauss(0.0, 12.0)
        mem_clock = cfg.nominal_mem_clock_mhz + rng.gauss(0.0, 8.0)
        ecc_corr = _poisson(rng, 0.25)
        ecc_uncorr = 0
        nvlink_err = _poisson(rng, 0.15)
        xid: tuple[int, ...] = ()
        throttled = False

        if fault is not None and t >= fault.start_min:
            progress = min(1.0, (t - fault.start_min) / (fault.event_min - fault.start_min))
            past_event = t >= fault.event_min
            if fault.kind is FaultKind.THERMAL:
                # Cooling failure: temperature ramps from this GPU's own
                # baseline to the throttle point (no step jump at fault
                # start), then pins above it while clocks are pulled down.
                start_temp = 67.0 + base.temp_offset_c
                ramp_temp = start_temp + (cfg.throttle_temp_c - start_temp) * progress
                temp = max(temp, ramp_temp + rng.gauss(0.0, 0.35))
                power = max(power, 655.0 + rng.gauss(0.0, 8.0))
                if past_event:
                    temp = cfg.throttle_temp_c + rng.uniform(0.5, 3.5)
                    sm_clock *= rng.uniform(0.70, 0.80)
                    throttled = True
            elif fault.kind is FaultKind.ECC:
                # Corrected-error rate grows exponentially ~0.5 -> 40/min;
                # uncorrected errors (and contained-ECC Xid 94) after event.
                lam = 0.5 * math.exp(math.log(80.0) * progress)
                ecc_corr += _poisson(rng, lam)
                if past_event:
                    ecc_uncorr += _poisson(rng, 0.25)
                    if ecc_uncorr and rng.random() < 0.7:
                        xid = (94,)
            elif fault.kind is FaultKind.CLOCK_DROP:
                # Clock deficit deepens 0% -> 22% at event, ~28% after,
                # with no thermal explanation (temp/power stay normal).
                deficit = 0.22 * progress if not past_event else 0.28
                sm_clock = cfg.nominal_sm_clock_mhz * (1.0 - deficit) + rng.gauss(0.0, 10.0)
                mem_clock *= 1.0 - 0.5 * deficit
            elif fault.kind is FaultKind.STRAGGLER:
                # Utilization sags away from job peers: ~92% -> 55% at
                # event, ~45% after; power follows utilization down.
                target = 92.0 - 37.0 * progress if not past_event else 45.0
                util = min(util, target + rng.gauss(0.0, 2.0))
                power = 300.0 + util * 3.4 + rng.gauss(0.0, 10.0)
                temp -= (92.0 - util) * 0.12
            elif fault.kind is FaultKind.NVLINK:
                # NVLink error rate grows exponentially ~0.2 -> 30/min;
                # Xid 74 (NVLink error) appears around/after the event.
                lam = 0.2 * math.exp(math.log(150.0) * progress)
                nvlink_err += _poisson(rng, lam)
                if past_event and rng.random() < 0.08:
                    xid = (74,)

        return TelemetrySample(
            timestamp_min=t,
            gpu_id=cfg.gpu_id(index),
            node_id=cfg.node_id(index),
            job_id=cfg.job_id(index),
            temperature_c=round(temp, 2),
            power_w=round(min(power, cfg.power_cap_w + 20.0), 1),
            power_cap_w=cfg.power_cap_w,
            sm_clock_mhz=round(sm_clock, 1),
            mem_clock_mhz=round(mem_clock, 1),
            utilization_pct=round(min(100.0, max(0.0, util)), 2),
            ecc_corrected_delta=ecc_corr,
            ecc_uncorrected_delta=ecc_uncorr,
            nvlink_errors_delta=nvlink_err,
            xid_codes=xid,
            throttled=throttled,
        )
