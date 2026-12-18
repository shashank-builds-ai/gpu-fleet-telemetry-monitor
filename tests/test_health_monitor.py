import pytest

from conftest import make_sample, make_window
from gpu_fleet_telemetry.detectors import DetectorConfig
from gpu_fleet_telemetry.health import score_gpu
from gpu_fleet_telemetry.models import (
    Alert,
    ReasonCode,
    Recommendation,
    Severity,
)
from gpu_fleet_telemetry.monitor import FleetMonitor

CFG = DetectorConfig()


def test_healthy_gpu_scores_high_and_ok():
    health = score_gpu(make_window(30), [], CFG, peer_median_util_pct=92.0)
    assert health.score >= 95
    assert health.recommendation is Recommendation.OK
    assert not health.needs_drain
    with pytest.raises(ValueError):
        score_gpu([], [], CFG)


def test_hot_throttled_gpu_drains():
    window = make_window(30, temperature_c=86.0, throttled=True, sm_clock_mhz=1350.0)
    health = score_gpu(window, [], CFG)
    assert health.score < 65
    assert health.needs_drain
    assert ReasonCode.THERMAL_THROTTLE_RISK in health.reason_codes


def test_uncorrected_ecc_drains_immediately():
    window = make_window(30, ecc_uncorrected_delta=lambda t: 1 if t == 29 else 0)
    alert = Alert(29, "gpu-000", ReasonCode.ECC_UNCORRECTED, Severity.CRITICAL, "x")
    health = score_gpu(window, [alert], CFG)
    assert health.recommendation is Recommendation.DRAIN_IMMEDIATELY
    assert ReasonCode.ECC_UNCORRECTED in health.reason_codes


def test_warning_alert_puts_gpu_on_watch():
    alert = Alert(
        29, "gpu-000", ReasonCode.CLOCK_DROP, Severity.WARNING, "x"
    )
    health = score_gpu(make_window(30), [alert], CFG)
    assert health.recommendation is Recommendation.WATCH
    assert health.score == pytest.approx(92.0)


def test_score_clamped_to_zero():
    window = make_window(
        30,
        temperature_c=95.0,
        throttled=True,
        sm_clock_mhz=900.0,
        ecc_corrected_delta=50,
        ecc_uncorrected_delta=3,
        nvlink_errors_delta=50,
        xid_codes=(79,),
    )
    health = score_gpu(window, [], CFG, peer_median_util_pct=95.0)
    assert health.score == 0.0
    assert health.recommendation is Recommendation.DRAIN_IMMEDIATELY



def _feed(monitor, samples):
    emitted = []
    for sample in samples:
        emitted.extend(monitor.ingest(sample))
    return emitted


def test_monitor_emits_and_deduplicates_alerts():
    monitor = FleetMonitor(cooldown_min=60)
    window = make_window(90, sm_clock_mhz=lambda t: 1830.0 if t < 20 else 1550.0)
    emitted = _feed(monitor, window)
    clock_alerts = [a for a in emitted if a.reason_code is ReasonCode.CLOCK_DROP]
    # Fires once, then again only after the 60-minute cooldown.
    assert 1 <= len(clock_alerts) <= 2
    assert clock_alerts[0].timestamp_min < 40


def test_monitor_escalation_bypasses_cooldown():
    monitor = FleetMonitor(cooldown_min=600)
    # Deficit deepens from warning (~12%) to critical (~28%) mid-stream.
    window = make_window(
        90,
        sm_clock_mhz=lambda t: 1830.0 if t < 20 else (1610.0 if t < 50 else 1320.0),
    )
    emitted = _feed(monitor, window)
    severities = [a.severity for a in emitted if a.reason_code is ReasonCode.CLOCK_DROP]
    assert severities == [Severity.WARNING, Severity.CRITICAL]


def test_monitor_rejects_out_of_order():
    monitor = FleetMonitor()
    monitor.ingest(make_sample(10))
    with pytest.raises(ValueError):
        monitor.ingest(make_sample(9))


def test_monitor_health_unknown_gpu():
    with pytest.raises(KeyError):
        FleetMonitor().health("gpu-999")


def test_monitor_straggler_uses_job_peers():
    monitor = FleetMonitor()
    for t in range(30):
        for i in range(8):
            util = 50.0 if i == 0 and t >= 20 else 92.0
            monitor.ingest(
                make_sample(t, gpu_id=f"gpu-{i:03d}", utilization_pct=util)
            )
    stragglers = [a for a in monitor.alerts if a.reason_code is ReasonCode.STRAGGLER]
    assert stragglers and all(a.gpu_id == "gpu-000" for a in stragglers)


def test_monitor_fleet_health_worst_first_and_drain_list():
    monitor = FleetMonitor()
    for t in range(30):
        monitor.ingest(make_sample(t, gpu_id="gpu-000"))
        monitor.ingest(
            make_sample(
                t, gpu_id="gpu-001", temperature_c=87.0, throttled=True,
                sm_clock_mhz=1300.0,
            )
        )
    fleet = monitor.fleet_health()
    assert [h.gpu_id for h in fleet] == ["gpu-001", "gpu-000"]
    assert [h.gpu_id for h in monitor.drain_list()] == ["gpu-001"]
    assert monitor.gpu_ids == ("gpu-000", "gpu-001")
