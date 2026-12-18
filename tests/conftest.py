import pytest

from gpu_fleet_telemetry.models import TelemetrySample


def make_sample(t=0.0, gpu_id="gpu-000", **overrides):
    fields = dict(
        timestamp_min=float(t),
        gpu_id=gpu_id,
        node_id="node-00",
        job_id="job-00",
        temperature_c=68.0,
        power_w=600.0,
        power_cap_w=700.0,
        sm_clock_mhz=1830.0,
        mem_clock_mhz=2619.0,
        utilization_pct=92.0,
    )
    fields.update(overrides)
    return TelemetrySample(**fields)


def make_window(n=60, gpu_id="gpu-000", **overrides):
    """n healthy 1-minute samples ending at t=n-1, with field overrides.

    An override may be a callable taking t, for ramps.
    """
    samples = []
    for t in range(n):
        fields = {
            k: (v(t) if callable(v) else v) for k, v in overrides.items()
        }
        samples.append(make_sample(t, gpu_id=gpu_id, **fields))
    return samples


@pytest.fixture
def sample_factory():
    return make_sample


@pytest.fixture
def window_factory():
    return make_window
