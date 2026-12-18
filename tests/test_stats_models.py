import pytest

from conftest import make_sample
from gpu_fleet_telemetry.models import FaultKind, PlantedFault, Severity
from gpu_fleet_telemetry.stats import linear_slope, mean, median, percentile


def test_mean_median():
    assert mean([1, 2, 3]) == 2.0
    assert median([3, 1, 2]) == 2.0
    assert median([1, 2, 3, 4]) == 2.5
    with pytest.raises(ValueError):
        mean([])
    with pytest.raises(ValueError):
        median([])


def test_percentile_interpolates():
    assert percentile([0, 10], 50) == 5.0
    assert percentile([1, 2, 3, 4], 0) == 1.0
    assert percentile([1, 2, 3, 4], 100) == 4.0
    assert percentile([7], 90) == 7.0
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_linear_slope():
    assert linear_slope([0, 1, 2, 3], [10, 10.5, 11, 11.5]) == pytest.approx(0.5)
    assert linear_slope([0, 1, 2], [5, 5, 5]) == 0.0
    assert linear_slope([1, 1], [5, 9]) == 0.0
    assert linear_slope([1], [5]) == 0.0
    with pytest.raises(ValueError):
        linear_slope([1, 2], [1])


def test_power_headroom():
    assert make_sample(power_w=630.0, power_cap_w=700.0).power_headroom_pct == pytest.approx(10.0)
    assert make_sample(power_w=700.0).power_headroom_pct == 0.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"utilization_pct": 101.0},
        {"power_cap_w": 0.0},
        {"ecc_corrected_delta": -1},
        {"gpu_id": ""},
    ],
)
def test_sample_validation(overrides):
    with pytest.raises(ValueError):
        make_sample(**overrides)


def test_planted_fault_and_severity():
    with pytest.raises(ValueError):
        PlantedFault("gpu-000", FaultKind.THERMAL, start_min=10, event_min=10)
    assert Severity.CRITICAL.rank > Severity.WARNING.rank
