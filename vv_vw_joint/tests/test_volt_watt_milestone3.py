"""Hossein's Volt-Watt GHI table rule (Milestone #3, comparison only), on invented intervals."""

import numpy
import pandas
import pytest

from vv_vw_joint.lib.joint_state import assess_intervals
from vv_vw_joint.lib.settings import SOLAR_ANALYTICS
from vv_vw_joint.lib.summaries import (
    fleet_summary,
    site_results,
    volt_watt_interval_cells,
)

# Limit at 256 V: curve 100 - (80 / 7) x 3 = 65.7%, + 4% = 69.7% of the rating.
LIMIT_256 = 1 - 0.8 / 7 * 3 + 0.04


def _intervals(rows):
    """rows: (voltage, active power, estimate); rating 1, all circuits present."""
    times = pandas.date_range("2025-01-15 11:00", periods=len(rows), freq="5min")
    frame = pandas.DataFrame(rows, columns=["voltage", "active_power", "estimate"])
    frame.insert(0, "site_id", 1)
    frame.insert(1, "t_aest", times)
    frame["reactive_power"] = -0.4
    frame["all_circuits_present"] = True
    frame["day"] = times.strftime("%Y-%m-%d")
    frame["month"] = times.strftime("%Y-%m")
    frame["rating"] = 1.0
    frame["number_of_pv_circuits"] = 1
    frame["cohort"] = "1P"
    return frame


CASES = _intervals(
    [
        (252.0, 0.90, 0.95),  # 0 at or below 253 V: not in scope
        (256.0, 0.40, 0.50),  # 1 estimate at or below the limit: left out
        (256.0, 0.60, 0.90),  # 2 estimate above the limit, P below it: pass
        (256.0, 0.80, numpy.nan),  # 3 no estimate, P above the limit: failure
        (256.0, 0.50, numpy.nan),  # 4 no estimate, P below the limit: pass (his rule)
        (256.0, 0.80, 0.90),  # 5 estimate above the limit, P above it: failure
    ]
)


@pytest.fixture(scope="module")
def assessed():
    return assess_intervals(CASES, SOLAR_ANALYTICS, "estimate")


def test_limit_is_the_curve_at_measured_voltage_plus_four_percent(assessed):
    assert assessed.loc[2, "volt_watt_milestone3_limit"] == pytest.approx(LIMIT_256)
    assert assessed.loc[0, "volt_watt_milestone3_limit"] == pytest.approx(1.04)


def test_states(assessed):
    assert assessed["volt_watt_milestone3_state"].tolist() == [
        "not_in_scope",
        "left_out",
        "pass",
        "failure",
        "pass",
        "failure",
    ]


def test_site_share_and_verdict_no_minimum(assessed):
    site = site_results(assessed).iloc[0]
    assert site["n_volt_watt_milestone3_failure"] == 2
    assert site["n_volt_watt_milestone3_pass"] == 2
    assert site["volt_watt_milestone3_failure_share"] == pytest.approx(0.5)
    assert site["volt_watt_milestone3_verdict"] == "non-conformant"


def test_fleet_row_and_side_by_side_table(assessed):
    sites = site_results(assessed)
    fleet = fleet_summary(sites)
    assert fleet["metric"].str.startswith("Milestone #3 GHI table").any()
    table = volt_watt_interval_cells(sites)
    assert list(table["cells"]["cell"]) == ["A1", "A2", "A3", "B1", "B2", "B3"]
    milestone3 = (
        table["rates"]
        .loc[table["rates"]["metric"].str.startswith("Milestone #3")]
        .iloc[0]
    )
    assert milestone3["pooled_failure_share"] == pytest.approx(0.5)
    # older tables without the metric: the fleet summary skips its row
    old = sites.drop(columns=[c for c in sites.columns if "milestone3" in c])
    assert not fleet_summary(old)["metric"].str.startswith("Milestone #3").any()


def test_without_estimate_every_interval_above_253_counts(assessed):
    no_estimate = assess_intervals(CASES.drop(columns=["estimate"]), SOLAR_ANALYTICS)
    states = no_estimate["volt_watt_milestone3_state"].tolist()
    assert "left_out" not in states and states[0] == "not_in_scope"
