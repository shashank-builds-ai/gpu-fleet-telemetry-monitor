from conftest import make_window
from gpu_fleet_telemetry import detectors
from gpu_fleet_telemetry.detectors import DetectorConfig
from gpu_fleet_telemetry.models import ReasonCode, Severity

CFG = DetectorConfig()


def test_thermal_predicts_before_throttle():
    # Ramp 68 -> 80.8C over the last 40 min (0.32 C/min), high power.
    window = make_window(
        60,
        temperature_c=lambda t: 68.0 if t < 20 else 68.0 + 0.32 * (t - 20),
        power_w=660.0,
    )
    alert = detectors.detect_thermal_throttle_risk(window, CFG)
    assert alert is not None
    assert alert.reason_code is ReasonCode.THERMAL_THROTTLE_RISK
    assert alert.evidence["slope_c_per_min"] > 0.22
    assert alert.evidence["projected_min_to_throttle"] < 45
    assert not window[-1].throttled  # prediction, not a throttle report


def test_thermal_quiet_when_flat():
    assert detectors.detect_thermal_throttle_risk(make_window(60), CFG) is None


def test_thermal_quiet_when_cool_despite_slope():
    window = make_window(60, temperature_c=lambda t: 55.0 + 0.3 * t, power_w=660.0)
    # Ends at 72.7C: below the minimum-temperature gate.
    assert detectors.detect_thermal_throttle_risk(window, CFG) is None


def test_thermal_quiet_with_power_headroom():
    window = make_window(
        60,
        temperature_c=lambda t: 68.0 if t < 20 else 68.0 + 0.32 * (t - 20),
        power_w=400.0,  # plenty of headroom: not a cooling failure signature
    )
    assert detectors.detect_thermal_throttle_risk(window, CFG) is None



def test_ecc_escalation_fires():
    window = make_window(
        60, ecc_corrected_delta=lambda t: 0 if t < 50 else 8
    )
    alert = detectors.detect_ecc_escalation(window, CFG)
    assert alert is not None
    assert alert.reason_code is ReasonCode.ECC_CORRECTED_ESCALATION
    assert alert.evidence["ratio"] >= 5


def test_ecc_quiet_at_healthy_rate():
    window = make_window(60, ecc_corrected_delta=lambda t: 1 if t % 4 == 0 else 0)
    assert detectors.detect_ecc_escalation(window, CFG) is None


def test_ecc_uncorrected_is_critical():
    window = make_window(60, ecc_uncorrected_delta=lambda t: 1 if t == 59 else 0)
    alert = detectors.detect_ecc_escalation(window, CFG)
    assert alert is not None
    assert alert.reason_code is ReasonCode.ECC_UNCORRECTED
    assert alert.severity is Severity.CRITICAL


def test_clock_drop_fires_when_busy():
    window = make_window(30, sm_clock_mhz=lambda t: 1830.0 if t < 20 else 1500.0)
    alert = detectors.detect_clock_drop(window, CFG)
    assert alert is not None
    assert alert.reason_code is ReasonCode.CLOCK_DROP
    assert alert.evidence["deficit_pct"] > 15


def test_clock_drop_quiet_when_idle():
    # Low clocks at low utilization are normal DVFS, not a fault.
    window = make_window(30, sm_clock_mhz=1200.0, utilization_pct=20.0)
    assert detectors.detect_clock_drop(window, CFG) is None


def test_clock_drop_ignores_single_dip():
    window = make_window(
        30, sm_clock_mhz=lambda t: 1000.0 if t == 29 else 1830.0
    )
    assert detectors.detect_clock_drop(window, CFG) is None


def test_straggler_fires_vs_peers():
    window = make_window(30, utilization_pct=lambda t: 92.0 if t < 20 else 55.0)
    alert = detectors.detect_straggler(window, CFG, peer_median_util_pct=93.0)
    assert alert is not None
    assert alert.reason_code is ReasonCode.STRAGGLER
    assert alert.evidence["gap_pct"] > 30


def test_straggler_quiet_when_peers_also_low():
    # Whole job slowed down (e.g. data loading): not a straggler GPU.
    window = make_window(30, utilization_pct=55.0)
    assert detectors.detect_straggler(window, CFG, peer_median_util_pct=58.0) is None
    assert detectors.detect_straggler(window, CFG, peer_median_util_pct=None) is None



def test_nvlink_escalation_fires():
    window = make_window(60, nvlink_errors_delta=lambda t: 0 if t < 50 else 9)
    alert = detectors.detect_nvlink_escalation(window, CFG)
    assert alert is not None
    assert alert.reason_code is ReasonCode.NVLINK_ERROR_ESCALATION


def test_nvlink_quiet_at_healthy_rate():
    window = make_window(60, nvlink_errors_delta=lambda t: 1 if t % 7 == 0 else 0)
    assert detectors.detect_nvlink_escalation(window, CFG) is None


def test_xid_event_is_critical():
    window = make_window(30, xid_codes=lambda t: (74,) if t == 29 else ())
    alert = detectors.detect_xid(window, CFG)
    assert alert is not None
    assert alert.reason_code is ReasonCode.XID_EVENT
    assert alert.severity is Severity.CRITICAL
    assert "74" in alert.message



def test_detectors_handle_empty_window():
    assert detectors.detect_thermal_throttle_risk([], CFG) is None
    assert detectors.detect_ecc_escalation([], CFG) is None
    assert detectors.detect_clock_drop([], CFG) is None
    assert detectors.detect_nvlink_escalation([], CFG) is None
    assert detectors.detect_xid([], CFG) is None
    assert detectors.detect_xid(make_window(30), CFG) is None
