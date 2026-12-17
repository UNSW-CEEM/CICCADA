"""
Per-interval states, flags and site summaries on invented intervals (no data needed).
Rating 1, so powers are fractions of the rating.
"""

import numpy
import pandas
import pytest

from vv_vw_joint.lib.joint_state import assess_intervals
from vv_vw_joint.lib.settings import SOLAR_ANALYTICS
from vv_vw_joint.lib.summaries import (
    site_day_table,
    site_results,
    volt_var_site_results,
)


def _intervals(rows, site_id=1, start="2025-01-15 10:00"):
    """rows: (voltage, active power, reactive power, all circuits present)."""
    times = pandas.date_range(start, periods=len(rows), freq="5min")
    frame = pandas.DataFrame(
        rows,
        columns=["voltage", "active_power", "reactive_power", "all_circuits_present"],
    )
    frame.insert(0, "site_id", site_id)
    frame.insert(1, "t_aest", times)
    frame["day"] = times.strftime("%Y-%m-%d")
    frame["month"] = times.strftime("%Y-%m")
    frame["rating"] = 1.0
    frame["number_of_pv_circuits"] = 1
    frame["cohort"] = "1P"
    return frame


CASES = _intervals(
    [
        (230.0, 0.50, 0.000, True),  # 0 deadband, no response required
        (250.0, 0.50, -0.333, True),  # 1 zone A, on the curve
        (250.0, 0.50, 0.000, True),  # 2 zone A, no response
        (
            258.0,
            0.75,
            -0.450,
            True,
        ),  # 3 Volt-Watt did not act; Q fine for the P it should have had
        (258.0, 0.4286, -0.450, True),  # 4 Volt-Watt acted, no estimate
        (250.0, 0.50, -0.333, False),  # 5 a PV circuit missing: invalid
        (250.0, 0.99, -0.140, True),  # 6 at the rating, Q trimmed instead of P
    ]
)


@pytest.fixture(scope="module")
def assessed():
    return assess_intervals(CASES, SOLAR_ANALYTICS)


def test_volt_var_states(assessed):
    assert assessed.loc[0, "volt_var_state"] == "not_required"
    assert assessed.loc[1, "volt_var_state"] == "conformant"
    assert assessed.loc[2, "volt_var_state"] == "nonconformant"
    assert assessed.loc[2, "volt_var_category"] == "inactive"
    assert assessed.loc[3, "volt_var_state"] == "nonconformant"


def test_volt_var_conformant_if_volt_watt_had_acted(assessed):
    """258 V, 75%: band [48.3, 64] at measured P; expected P 42.9% -> band [40, 64]."""
    row = assessed.loc[3]
    assert row["volt_var_category_at_expected_power"] == "pass"
    assert bool(row["volt_var_conformant_if_volt_watt_had_acted"])
    assert bool(row["volt_watt_changed_volt_var_band"])
    assert row["expected_active_power_without_estimate"] == pytest.approx(
        1 - (0.8 / 7) * 5
    )


def test_volt_watt_states(assessed):
    assert assessed.loc[0, "volt_watt_state"] == "not_exposed"
    assert (
        assessed.loc[1, "volt_watt_state"] == "not_exposed"
    )  # 250 V: below the tolerant start (255.65 V)
    assert (
        assessed.loc[3, "volt_watt_state"] == "nonconformant_measured_only"
    )  # 75% above the 73.1% ceiling
    assert (
        assessed.loc[4, "volt_watt_state"] == "unknown"
    )  # no estimate, at or below the ceiling


def test_volt_watt_states_with_an_estimate():
    frame = CASES.iloc[[3, 4]].reset_index(drop=True).assign(estimate=[0.95, 0.95])
    assessed = assess_intervals(
        frame, SOLAR_ANALYTICS, available_power_estimate_column="estimate"
    )
    assert assessed.loc[0, "volt_watt_state"] == "nonconformant_confirmed"
    assert assessed.loc[1, "volt_watt_state"] == "conformant"
    frame_low = frame.assign(estimate=[0.30, 0.30])
    assessed_low = assess_intervals(
        frame_low, SOLAR_ANALYTICS, available_power_estimate_column="estimate"
    )
    assert assessed_low.loc[1, "volt_watt_state"] == "not_required"
    assert assessed_low.loc[0, "volt_watt_state"] == "nonconformant_measured_only"


def test_invalid_interval(assessed):
    row = assessed.loc[5]
    assert not row["valid"]
    assert row["volt_var_state"] is None
    assert row["volt_watt_state"] is None


def test_active_power_priority_flag(assessed):
    assert bool(assessed.loc[6, "active_power_priority_suspect"])
    assert not assessed.loc[[0, 1, 2, 3, 4, 5], "active_power_priority_suspect"].any()


def test_trip_off_and_ramp_flags():
    rows = [
        (259.0, 0.80, -0.60, True),  # 0
        (259.0, 0.80, -0.60, True),  # 1 10-minute mean 259 V
        (240.0, 0.00, 0.00, True),  # 2 output drops: trip
        (238.0, 0.00, 0.00, True),  # 3 off
        (238.0, 0.00, 0.00, True),  # 4 off
        (238.0, 0.30, 0.00, True),  # 5 ramp
        (238.0, 0.60, 0.00, True),  # 6 ramp
        (238.0, 0.80, 0.00, True),  # 7 normal
    ]
    assessed = assess_intervals(_intervals(rows), SOLAR_ANALYTICS)
    assert assessed["trip_suspect"].tolist() == [
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert assessed["off_after_trip"].tolist() == [
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        False,
    ]
    assert assessed["ramp_after_trip"].tolist() == [
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        False,
    ]


def test_no_trip_without_high_voltage():
    rows = [
        (245.0, 0.80, -0.2, True),
        (245.0, 0.80, -0.2, True),
        (245.0, 0.0, 0.0, True),
    ]
    assessed = assess_intervals(_intervals(rows), SOLAR_ANALYTICS)
    assert not assessed["trip_suspect"].any()


def test_conformance_frequency_is_one_minus_nonconformance(assessed):
    results = volt_var_site_results(assessed)
    row = results.iloc[0]
    assert row["conformance_frequency"] == pytest.approx(
        1 - row["nonconformance_frequency"]
    )
    assert row["n_valid"] == 6


def test_site_results_and_day_table(assessed):
    table = site_results(assessed)
    assert len(table) == 1
    for column in (
        "volt_var_conformance_frequency",
        "volt_watt_conformance_frequency",
        "n_trip_suspect",
    ):
        assert column in table.columns
    days = site_day_table(assessed)
    assert days.loc[0, "exposure_group"] == "both_exposed"
    assert days.loc[0, "n_volt_watt_exposed"] == 2


def test_unsorted_input_is_kept_in_order():
    shuffled = CASES.iloc[numpy.r_[3, 0, 1]].reset_index(drop=True)
    assessed = assess_intervals(shuffled, SOLAR_ANALYTICS)
    assert assessed["voltage"].tolist() == [258.0, 230.0, 250.0]


def test_band_at_expected_power_option():
    """258 V, 75%, Volt-Watt did not act: non-conformant at measured P, conformant at expected P."""
    measured = assess_intervals(CASES.iloc[[3]].reset_index(drop=True), SOLAR_ANALYTICS)
    assert measured.loc[0, "volt_var_state"] == "nonconformant"
    assert measured.loc[0, "volt_var_state_at_expected_power"] == "conformant"
    expected_settings = SOLAR_ANALYTICS.with_changes(volt_var_band_power="expected")
    full = assess_intervals(CASES, expected_settings)
    results_expected = volt_var_site_results(full)
    results_measured = volt_var_site_results(full, volt_var_band_power="measured")
    assert results_expected.loc[0, "volt_var_band_power"] == "expected"
    assert (
        results_expected.loc[0, "n_A_pass"] == results_measured.loc[0, "n_A_pass"] + 1
    )
