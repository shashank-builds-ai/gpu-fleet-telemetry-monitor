import json

import pytest

from gpu_fleet_telemetry.cli import main
from gpu_fleet_telemetry.evaluation import run_evaluation


@pytest.fixture(scope="module")
def result42():
    """Shared seed-42 evaluation (the full 64-GPU run is the slow part)."""
    return run_evaluation(seed=42)


def test_evaluation_detects_most_faults_before_event(result42):
    result = result42
    assert result.num_faults == 15
    assert result.num_samples == 64 * 361
    assert result.recall_before_event >= 0.8
    assert result.mean_lead_min > 5
    assert result.min_lead_min > 0
    assert result.max_lead_min >= result.median_lead_min >= result.min_lead_min
    assert set(result.lead_by_kind) == {"thermal", "ecc", "clock_drop", "straggler", "nvlink"}
    assert all(lead > 0 for lead in result.lead_by_kind.values())



def test_evaluation_false_alert_rate_is_low(result42):
    result = result42
    assert result.healthy_gpu_hours == 49 * 6
    assert result.false_alerts_per_100_gpu_hours < 2.0
    assert result.alert_precision > 0.8


def test_evaluation_drain_list_accuracy(result42):
    result = result42
    assert result.faulty_drained >= 12
    assert result.healthy_drained == 0


def test_evaluation_reproducible():
    a = run_evaluation(seed=123, num_gpus=32, num_faults=10)
    b = run_evaluation(seed=123, num_gpus=32, num_faults=10)
    assert a.as_dict() == b.as_dict()
    assert json.loads(json.dumps(a.as_dict()))["num_faults"] == 10



def test_evaluation_no_faults_no_alerts_expected():
    result = run_evaluation(seed=42, num_gpus=16, duration_min=180, num_faults=0)
    assert result.num_faults == 0
    assert result.recall_before_event == 0.0
    assert result.false_alert_episodes == result.total_alert_episodes


def test_cli_evaluate(capsys):
    assert main(["evaluate", "--seed", "42", "--gpus", "32", "--faults", "10"]) == 0
    out = capsys.readouterr().out
    assert "synthetic" in out.lower()
    assert "lead time" in out.lower()


def test_cli_evaluate_json(capsys):
    assert main(["evaluate", "--seed", "42", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["num_gpus"] == 64
    assert payload["num_faults"] == 15


def test_cli_demo(capsys):
    assert main(["demo", "--seed", "42", "--gpus", "16", "--duration-min", "180",
                 "--faults", "5", "--top", "5"]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out
    assert "health score" in out
