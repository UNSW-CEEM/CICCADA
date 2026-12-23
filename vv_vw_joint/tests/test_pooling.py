"""Combining months into one verdict per site (pool_site_results), on invented intervals."""

import numpy
import pandas
import pytest

from vv_vw_joint.lib.joint_state import assess_intervals
from vv_vw_joint.lib.settings import SOLAR_ANALYTICS
from vv_vw_joint.lib.summaries import pool_site_results, site_results


def _intervals(start, rows, site_id=1):
    """rows: (voltage, active power, reactive power, estimate); rating 1."""
    times = pandas.date_range(start, periods=len(rows), freq="5min")
    frame = pandas.DataFrame(
        rows, columns=["voltage", "active_power", "reactive_power", "estimate"]
    )
    frame.insert(0, "site_id", site_id)
    frame.insert(1, "t_aest", times)
    frame["all_circuits_present"] = True
    frame["day"] = times.strftime("%Y-%m-%d")
    frame["month"] = times.strftime("%Y-%m")
    frame["rating"] = 1.0
    frame["number_of_pv_circuits"] = 1
    frame["cohort"] = "1P"
    return frame


ROWS = [
    (250.0, 0.50, -0.333, 0.6),
    (250.0, 0.50, 0.000, 0.6),
    (256.0, 0.60, -0.5, 0.9),
    (256.0, 0.80, -0.5, numpy.nan),
    (256.0, 0.50, -0.5, numpy.nan),
    (230.0, 0.50, 0.0, 0.6),
] * 4


@pytest.fixture(scope="module")
def two_months():
    january = _intervals("2025-01-20 10:00", ROWS)
    february = _intervals("2025-02-10 10:00", ROWS[:12])
    both = pandas.concat([january, february], ignore_index=True)
    return assess_intervals(both, SOLAR_ANALYTICS, "estimate")


def test_pooled_equals_assessing_the_period_at_once(two_months):
    monthly = site_results(two_months)
    assert len(monthly) == 2
    pooled = pool_site_results(monthly).iloc[0]
    whole = site_results(two_months.assign(month="2025-01")).iloc[0]
    for column in (
        "n_valid",
        "volt_var_n_A",
        "volt_var_required_response_nonconformance_rate",
        "volt_var_required_response_rate_verdict",
        "volt_var_conformance_frequency",
        "n_volt_watt_exposed",
        "volt_watt_required_response_rate_verdict",
        "volt_watt_milestone3_failure_share",
        "volt_watt_milestone3_verdict",
        "volt_watt_required_response_rate_milestone3_tolerances_verdict",
    ):
        if isinstance(whole[column], str):
            assert pooled[column] == whole[column], column
        else:
            assert pooled[column] == pytest.approx(whole[column], nan_ok=True), column
    assert pooled["n_months"] == 2
    assert (pooled["first_month"], pooled["last_month"]) == ("2025-01", "2025-02")


def test_minimum_applies_to_the_totals(two_months):
    """Too few zone A intervals in each month alone, enough over both."""
    monthly = site_results(two_months)
    pooled = pool_site_results(monthly).iloc[0]
    assert pooled["volt_var_n_A"] == monthly["volt_var_n_A"].sum()


def test_old_tables_without_counts_are_refused(two_months):
    monthly = site_results(two_months)
    old = monthly.drop(
        columns=[c for c in monthly.columns if c.startswith("volt_var_count_")]
    )
    with pytest.raises(ValueError, match="re-run"):
        pool_site_results(old)


def test_runs_on_a_site_list_never_use_the_whole_month_name():
    from vv_vw_joint.lib import pipeline
    from vv_vw_joint.lib.settings import SOLAR_ANALYTICS

    whole = pipeline.table_paths("2025-01", SOLAR_ANALYTICS, None, "pvlib_bom")
    pilot = pipeline.table_paths(
        "2025-01", SOLAR_ANALYTICS, None, "pvlib_bom", run_label="pilot"
    )
    assert "all_sites" in whole["site_results"].name
    assert "_pilot_" in pilot["site_results"].name
    assert "all_sites" not in pilot["site_results"].name
    with pytest.raises(ValueError):
        pipeline.table_paths("2025-01", SOLAR_ANALYTICS, run_label="all_sites")
    with pytest.raises(ValueError, match="run_label"):
        pipeline.run_month("2025-01", SOLAR_ANALYTICS, site_ids=[1])


def test_table_names_record_changed_tolerances():
    from vv_vw_joint.lib import pipeline
    from vv_vw_joint.lib.settings import SOLAR_ANALYTICS

    default = pipeline.table_paths("2025-01", SOLAR_ANALYTICS, None, "pvlib_bom")[
        "site_results"
    ].name
    changed = pipeline.table_paths(
        "2025-01",
        SOLAR_ANALYTICS.with_changes(voltage_tolerance=0.0),
        None,
        "pvlib_bom",
    )["site_results"].name
    assert "tolerances" not in default  # existing fleet tables keep their names
    assert "_tolerances_q4_p4_v0" in changed and changed != default
