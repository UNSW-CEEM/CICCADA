"""Curtailment energy on invented intervals (no data needed). Rating 1 kW."""

import numpy
import pandas
import pytest

from vv_vw_joint.lib import curtailment
from vv_vw_joint.lib.joint_state import assess_intervals
from vv_vw_joint.lib.settings import SOLAR_ANALYTICS

HOURS = 5 / 60


def _intervals(rows):
    """rows: (voltage, active power, reactive power, estimate, all circuits present)."""
    times = pandas.date_range("2025-01-15 10:00", periods=len(rows), freq="5min")
    frame = pandas.DataFrame(
        rows,
        columns=[
            "voltage",
            "active_power",
            "reactive_power",
            "available_power_estimate",
            "all_circuits_present",
        ],
    )
    frame.insert(0, "site_id", 1)
    frame.insert(1, "t_aest", times)
    frame["day"] = times.strftime("%Y-%m-%d")
    frame["month"] = times.strftime("%Y-%m")
    frame["rating"] = 1.0
    frame["number_of_pv_circuits"] = 1
    frame["cohort"] = "1P"
    return frame


CASES = _intervals(
    [
        (250.8, 0.933, -0.36, 1.0, True),  # 0 circle binds: loss 0.067 to Volt-VAr
        (258.0, 0.4286, -0.60, 1.0, True),  # 1 Volt-Watt binds: loss 0.571 to Volt-Watt
        (
            230.0,
            0.50,
            0.00,
            0.6,
            True,
        ),  # 2 no limit; P below estimate: over-curtailment 0.1
        (230.0, 0.50, 0.00, numpy.nan, True),  # 3 no estimate
        (230.0, 1.00, 0.00, 1.2, True),  # 4 estimate above the rating: clipped 0.2
        (250.8, 0.50, -0.36, 1.0, False),  # 5 invalid (a circuit missing)
    ]
)


@pytest.fixture(scope="module")
def assessed():
    return assess_intervals(CASES, SOLAR_ANALYTICS, "available_power_estimate")


@pytest.fixture(scope="module")
def split(assessed):
    return curtailment.interval_curtailment(assessed, SOLAR_ANALYTICS)


def test_only_valid_intervals(split):
    assert list(split.index) == [0, 1, 2, 3, 4]


def test_binding_limit_per_interval(split):
    circle = numpy.sqrt(1 - 0.36**2)
    assert split.loc[0, "binding_limit_volt_var_loss"] == pytest.approx(1 - circle)
    assert split.loc[0, "binding_limit_volt_watt_loss"] == pytest.approx(0.0)
    volt_watt_cap = 1 - 80 / 7 * 5 / 100  # 42.9 % at 258 V
    assert split.loc[1, "binding_limit_volt_watt_loss"] == pytest.approx(
        1 - volt_watt_cap
    )
    assert split.loc[1, "binding_limit_volt_var_loss"] == pytest.approx(0.0)
    assert split.loc[1, "volt_var_alone_loss"] == pytest.approx(0.2)
    assert split.loc[1, "alone_overlap"] == pytest.approx(0.2)


def test_over_curtailment_clipping_and_missing(split):
    assert split.loc[2, "joint_loss"] == pytest.approx(0.0)
    assert split.loc[2, "over_curtailment"] == pytest.approx(0.1)
    assert numpy.isnan(split.loc[3, "joint_loss"]) and not split.loc[3, "has_estimate"]
    assert split.loc[4, "clipped_power"] == pytest.approx(0.2)
    assert split.loc[4, "available_power"] == pytest.approx(1.0)
    assert split.loc[4, "joint_loss"] == pytest.approx(0.0)


def test_low_power_flagged_over_curtailment_is_separate(assessed):
    flagged = assessed.copy()
    flagged.loc[2, "trip_suspect"] = True
    split = curtailment.interval_curtailment(flagged, SOLAR_ANALYTICS)
    assert split.loc[2, "over_curtailment"] == pytest.approx(0.0)
    assert split.loc[2, "over_curtailment_low_power_flagged"] == pytest.approx(0.1)


def test_site_energy_and_coverage(assessed):
    site = curtailment.site_curtailment(assessed, SOLAR_ANALYTICS).iloc[0]
    assert site["n_valid"] == 5 and site["n_with_estimate"] == 4
    assert site["estimate_coverage"] == pytest.approx(0.8)
    circle = numpy.sqrt(1 - 0.36**2)
    volt_watt_cap = 1 - 80 / 7 * 5 / 100
    assert site["binding_limit_volt_var_loss"] == pytest.approx((1 - circle) * HOURS)
    assert site["binding_limit_volt_watt_loss"] == pytest.approx(
        (1 - volt_watt_cap) * HOURS
    )
    assert site["joint_loss"] == pytest.approx(
        site["binding_limit_volt_var_loss"] + site["binding_limit_volt_watt_loss"]
    )
    assert site["clipped_energy"] == pytest.approx(0.2 * HOURS)
    assert site["available_energy"] == pytest.approx(3.6 * HOURS)
    assert site["n_curtailed_binding_circle"] == 1
    assert site["n_curtailed_binding_volt_watt"] == 1


def test_every_method_sums_to_the_joint_loss(assessed):
    site = curtailment.site_curtailment(assessed, SOLAR_ANALYTICS)
    methods = curtailment.method_table(site)
    for _, row in methods.iterrows():
        if row["method"] in ("each alone",) or row["method"].startswith("each alone:"):
            continue
        assert row["sum_mwh"] == pytest.approx(row["joint_loss_mwh"])


def test_energy_balance_identity(assessed):
    balance = curtailment.energy_balance(
        curtailment.site_curtailment(assessed, SOLAR_ANALYTICS)
    )
    residual = balance.loc[balance["term"].str.startswith("identity"), "mwh"].iloc[0]
    assert residual == pytest.approx(0.0, abs=1e-12)
    assert balance.attrs["intervals_with_estimate"] == 4


def test_site_day_table_and_groups(assessed):
    days = curtailment.site_day_curtailment(assessed, SOLAR_ANALYTICS)
    assert len(days) == 1 and "joint_loss_kwh" in days.columns
    site = curtailment.site_curtailment(assessed, SOLAR_ANALYTICS)
    by_cohort = curtailment.by_group(site, "cohort")
    assert by_cohort.loc[0, "cohort"] == "1P"
    metadata = pandas.DataFrame(
        {"site_id": [1], "dc_capacity_kw": [1.25], "ac_capacity_kw": [1.0]}
    )
    by_ratio = curtailment.by_group(site, "dc_ac_ratio", metadata)
    assert by_ratio.loc[0, "dc_ac_ratio"] == "[1.2, 1.3)"
    with pytest.raises(ValueError):
        curtailment.by_group(site, "dc_ac_ratio")


def test_case_days_and_day_curtailment(assessed):
    from vv_vw_joint.lib import explorer
    from vv_vw_joint.lib.summaries import site_day_table

    days = site_day_table(assessed).merge(
        curtailment.site_day_curtailment(assessed, SOLAR_ANALYTICS),
        on=["site_id", "day"],
    )
    assert "n_volt_watt_conformant" in days.columns
    counts = explorer.case_counts(days)
    assert set(counts["case"]) == set(explorer.CASES)
    volt_watt_days = explorer.find_case_days(days, "volt_watt_sets_curtailment")
    assert (
        len(volt_watt_days) == 1
        and volt_watt_days.loc[0, "binding_limit_volt_watt_loss_kwh"] > 0
    )
    with pytest.raises(ValueError):
        explorer.find_case_days(
            days.drop(columns=["joint_loss_kwh"]), "volt_watt_sets_curtailment"
        )
    with pytest.raises(ValueError):
        explorer.find_case_days(days, "not_a_case")
    summary = explorer.day_curtailment(assessed, SOLAR_ANALYTICS)
    site = curtailment.site_curtailment(assessed, SOLAR_ANALYTICS).iloc[0]
    assert summary.loc[
        "curtailment required by the two modes (kWh)", "value"
    ] == pytest.approx(site["joint_loss"])


def test_volt_watt_working_needs_the_ten_percent_rule():
    """One response and many failures on a day is failing, not working."""
    from vv_vw_joint.lib import explorer

    days = pandas.DataFrame(
        {
            "n_volt_watt_conformant": [1, 19, 0, 0],
            "n_volt_watt_nonconformant_confirmed": [40, 1, 0, 0],
            "n_volt_watt_nonconformant_measured_only": [13, 0, 5, 0],
            "n_volt_watt_failures": [53, 1, 5, 0],
        }
    )
    assert explorer._volt_watt_working(days).tolist() == [False, True, False, False]
    assert explorer._volt_watt_failing(days).tolist() == [True, False, True, False]


def test_volt_watt_working_minimum_required_per_day():
    """The per-day minimum is an option: 1 by default, higher drops short days."""
    from vv_vw_joint.lib import explorer

    days = pandas.DataFrame(
        {
            "n_volt_watt_conformant": [3, 20],
            "n_volt_watt_nonconformant_confirmed": [0, 1],
            "n_volt_watt_nonconformant_measured_only": [0, 0],
            "n_volt_watt_failures": [0, 1],
        }
    )
    assert explorer.VOLT_WATT_MIN_REQUIRED_PER_DAY == 1
    assert explorer._volt_watt_working(days).tolist() == [True, True]
    assert explorer._volt_watt_working(days, 6).tolist() == [False, True]
    # failing is unchanged by the minimum
    assert explorer._volt_watt_failing(days).tolist() == [False, False]
    with pytest.raises(ValueError):
        explorer._volt_watt_working(days, 0)


def test_site_summary_month_and_day(assessed):
    from vv_vw_joint.lib import explorer
    from vv_vw_joint.lib.summaries import site_results

    month = site_results(assessed)
    table = explorer.site_summary(month, assessed, "2025-01")
    assert list(table.columns) == ["2025-01", "2025-01-15"]
    assert table.loc[("Data", "valid intervals"), "2025-01"] == 5
    assert table.loc[("Data", "valid intervals"), "2025-01-15"] == 5
    assert ("Volt-Watt, Milestone #3", "failure share") in table.index
