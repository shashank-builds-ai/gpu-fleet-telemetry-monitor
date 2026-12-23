"""Fleet report export tests (JSON / Markdown / CSV snapshots)."""

import csv
import io
import json

from gpu_fleet_telemetry import FleetMonitor, build_fleet_report


def _monitor_with_fault(sample_factory):
    """Two GPUs: one healthy, one with uncorrected ECC (immediately critical)."""
    monitor = FleetMonitor()
    for t in range(30):
        monitor.ingest(sample_factory(t, gpu_id="gpu-ok", job_id="job-a"))
        monitor.ingest(
            sample_factory(
                t,
                gpu_id="gpu-bad",
                job_id="job-b",
                ecc_uncorrected_delta=1 if t == 29 else 0,
            )
        )
    return monitor


def test_empty_monitor_yields_well_formed_empty_report():
    report = build_fleet_report(FleetMonitor())
    assert report.gpu_count == 0
    assert report.mean_score is None and report.worst_score is None
    assert report.drain_list == () and report.healthy is True
    assert set(report.recommendation_counts.values()) == {0}
    assert "No GPUs" in report.to_markdown()
    assert report.to_csv().strip().count("\n") == 0  # header only
    assert json.loads(report.to_json())["gpu_count"] == 0


def test_report_counts_scores_and_drain_list(sample_factory):
    report = build_fleet_report(_monitor_with_fault(sample_factory))
    assert report.gpu_count == 2
    assert report.drain_list == ("gpu-bad",)
    assert report.healthy is False
    assert report.worst_score < report.mean_score
    assert sum(report.recommendation_counts.values()) == 2
    assert report.alert_counts_by_severity["critical"] >= 1
    assert report.alert_counts_by_reason.get("ECC_UNCORRECTED", 0) >= 1
    # Worst-first ordering, matching fleet_health().
    assert report.gpus[0]["gpu_id"] == "gpu-bad"
    assert report.gpus[0]["score"] <= report.gpus[1]["score"]


def test_report_json_is_machine_readable_and_labelled_synthetic(sample_factory):
    data = json.loads(build_fleet_report(_monitor_with_fault(sample_factory)).to_json())
    assert data["synthetic"] is True
    assert "Synthetic" in data["note"]
    assert data["drain_list"] == ["gpu-bad"]
    assert data["healthy"] is False
    bad = next(g for g in data["gpus"] if g["gpu_id"] == "gpu-bad")
    assert "ECC_UNCORRECTED" in bad["reason_codes"]
    assert any(a["gpu_id"] == "gpu-bad" for a in data["alerts"])


def test_report_markdown_summarizes_attention_and_reasons(sample_factory):
    md = build_fleet_report(_monitor_with_fault(sample_factory)).to_markdown()
    assert md.startswith("# GPU fleet health report")
    assert "Synthetic telemetry only" in md
    assert "gpu-bad" in md and "ECC_UNCORRECTED" in md
    assert "| GPU | Score |" in md
    # The healthy GPU needs no attention row.
    assert "| gpu-ok |" not in md


def test_report_csv_one_row_per_gpu_worst_first(sample_factory):
    text = build_fleet_report(_monitor_with_fault(sample_factory)).to_csv()
    rows = list(csv.DictReader(io.StringIO(text)))
    assert [r["gpu_id"] for r in rows] == ["gpu-bad", "gpu-ok"]
    assert float(rows[0]["score"]) <= float(rows[1]["score"])
    assert "ECC_UNCORRECTED" in rows[0]["reason_codes"]
    assert rows[1]["recommendation"] == "OK"


def test_healthy_fleet_report(sample_factory):
    monitor = FleetMonitor()
    for t in range(30):
        monitor.ingest(sample_factory(t, gpu_id="gpu-000"))
    report = build_fleet_report(monitor)
    assert report.healthy is True
    assert report.drain_list == ()
    assert report.recommendation_counts["OK"] == 1
    assert "All GPUs are OK" in report.to_markdown()


def test_report_is_a_snapshot_not_a_live_view(sample_factory):
    monitor = FleetMonitor()
    for t in range(10):
        monitor.ingest(sample_factory(t, gpu_id="gpu-000"))
    report = build_fleet_report(monitor)
    monitor.ingest(
        sample_factory(10, gpu_id="gpu-000", ecc_uncorrected_delta=3)
    )
    # The frozen report must not change when the monitor moves on.
    assert report.alerts == ()
    assert report.drain_list == ()
    assert build_fleet_report(monitor).drain_list == ("gpu-000",)
