import pytest

from gpu_fleet_telemetry.generator import FleetConfig, SyntheticFleetGenerator
from gpu_fleet_telemetry.models import FaultKind, PlantedFault


def small(**kwargs):
    kwargs.setdefault("num_gpus", 16)
    kwargs.setdefault("duration_min", 180)
    kwargs.setdefault("seed", 42)
    return SyntheticFleetGenerator(FleetConfig(**kwargs))


def test_config_validation():
    with pytest.raises(ValueError):
        FleetConfig(num_gpus=0)
    with pytest.raises(ValueError):
        FleetConfig(duration_min=0)
    with pytest.raises(ValueError):
        FleetConfig(duration_min=10, sample_interval_min=20)


def test_sample_count_and_sorting():
    dataset = small().generate(())
    assert len(dataset.samples) == 16 * 181
    keys = [(s.timestamp_min, s.gpu_id) for s in dataset.samples]
    assert keys == sorted(keys)


def test_node_and_job_assignment():
    dataset = small().generate(())
    first = {s.gpu_id: s for s in dataset.samples if s.timestamp_min == 0}
    assert first["gpu-000"].node_id == "node-00"
    assert first["gpu-008"].node_id == "node-01"
    assert first["gpu-007"].job_id == first["gpu-000"].job_id
    assert first["gpu-008"].job_id != first["gpu-000"].job_id


def test_reproducible_from_seed():
    a = small(seed=5).generate(small(seed=5).plant_faults(5))
    b = small(seed=5).generate(small(seed=5).plant_faults(5))
    assert a.samples == b.samples
    assert a.faults == b.faults
    assert small(seed=6).generate(()).samples != small(seed=5).generate(()).samples



def test_plant_faults_cycles_kinds_and_unique_gpus():
    faults = small(num_gpus=64, duration_min=360).plant_faults(15)
    assert len(faults) == 15
    assert len({f.gpu_id for f in faults}) == 15
    for kind in FaultKind:
        assert sum(1 for f in faults if f.kind is kind) == 3
    assert all(f.event_min <= 360 for f in faults)



def test_generate_rejects_duplicate_fault_gpu():
    fault = PlantedFault("gpu-000", FaultKind.ECC, 10, 70)
    with pytest.raises(ValueError):
        small().generate((fault, fault))


def test_healthy_gpu_ids_excludes_faulty():
    gen = small()
    faults = gen.plant_faults(5)
    dataset = gen.generate(faults)
    assert len(dataset.healthy_gpu_ids) == 16 - 5
    assert not (dataset.healthy_gpu_ids & {f.gpu_id for f in faults})


def _gpu_series(dataset, gpu_id):
    return [s for s in dataset.samples if s.gpu_id == gpu_id]


def test_thermal_fault_throttles_after_event():
    fault = PlantedFault("gpu-000", FaultKind.THERMAL, start_min=60, event_min=105)
    dataset = small().generate((fault,))
    series = _gpu_series(dataset, "gpu-000")
    before = [s for s in series if s.timestamp_min < 60]
    after = [s for s in series if s.timestamp_min > 110]
    assert not any(s.throttled for s in before)
    assert all(s.throttled for s in after)
    assert max(s.temperature_c for s in after) > 83.0
    assert max(s.sm_clock_mhz for s in after) < 0.85 * 1830


def test_ecc_fault_rate_escalates():
    fault = PlantedFault("gpu-001", FaultKind.ECC, start_min=60, event_min=120)
    dataset = small().generate((fault,))
    series = _gpu_series(dataset, "gpu-001")
    early = sum(s.ecc_corrected_delta for s in series if 30 <= s.timestamp_min < 60)
    late = sum(s.ecc_corrected_delta for s in series if 110 <= s.timestamp_min < 120)
    assert late > early + 50


def test_clock_drop_fault_deepens_deficit():
    fault = PlantedFault("gpu-002", FaultKind.CLOCK_DROP, start_min=60, event_min=90)
    dataset = small().generate((fault,))
    series = _gpu_series(dataset, "gpu-002")
    after = [s.sm_clock_mhz for s in series if s.timestamp_min > 100]
    assert max(after) < 0.80 * 1830
    # No thermal explanation: temperature stays in the healthy band.
    assert max(s.temperature_c for s in series) < 80.0


def test_straggler_fault_utilization_collapses():
    fault = PlantedFault("gpu-003", FaultKind.STRAGGLER, start_min=60, event_min=100)
    dataset = small().generate((fault,))
    series = _gpu_series(dataset, "gpu-003")
    peers = _gpu_series(dataset, "gpu-004")
    after = [s.utilization_pct for s in series if s.timestamp_min > 110]
    peer_after = [s.utilization_pct for s in peers if s.timestamp_min > 110]
    assert max(after) < 60.0
    assert min(peer_after) > 75.0


def test_nvlink_fault_error_rate_escalates():
    fault = PlantedFault("gpu-005", FaultKind.NVLINK, start_min=60, event_min=110)
    dataset = small().generate((fault,))
    series = _gpu_series(dataset, "gpu-005")
    early = sum(s.nvlink_errors_delta for s in series if 30 <= s.timestamp_min < 60)
    late = sum(s.nvlink_errors_delta for s in series if 100 <= s.timestamp_min < 110)
    assert late > early + 50


def test_healthy_fleet_stays_in_band():
    dataset = small().generate(())
    assert max(s.temperature_c for s in dataset.samples) < 80.0
    assert not any(s.throttled for s in dataset.samples)
    assert not any(s.ecc_uncorrected_delta for s in dataset.samples)
    assert not any(s.xid_codes for s in dataset.samples)
