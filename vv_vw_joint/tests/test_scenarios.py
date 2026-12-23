"""What-if scenarios (notebook 03, section 6) on invented intervals (no data needed)."""

import pandas
import pytest

from vv_vw_joint.lib import scenarios
from vv_vw_joint.lib.joint_state import assess_intervals
from vv_vw_joint.lib.settings import SOLAR_ANALYTICS


def _intervals(rows):
    """rows: (voltage, active power, reactive power, estimate); rating 1."""
    times = pandas.date_range("2025-01-15 10:00", periods=len(rows), freq="5min")
    frame = pandas.DataFrame(
        rows, columns=["voltage", "active_power", "reactive_power", "estimate"]
    )
    frame.insert(0, "site_id", 1)
    frame.insert(1, "t_aest", times)
    frame["all_circuits_present"] = True
    frame["day"] = times.strftime("%Y-%m-%d")
    frame["month"] = times.strftime("%Y-%m")
    frame["rating"] = 1.0
    frame["number_of_pv_circuits"] = 1
    frame["cohort"] = "1P"
    return frame


def test_scenario_routes_choices_and_rejects_unknown_ones():
    base = scenarios.baseline(SOLAR_ANALYTICS, "pvlib_bom")
    changed = scenarios.scenario(
        base,
        reactive_power_tolerance=0.02,
        voltage_offset="constant",
        voltage_offset_constant=1.8,
        estimate_source="stage1_ghi",
        volt_watt_counting="milestone3_ghi",
    )
    assert changed.settings.reactive_power_tolerance == 0.02
    assert changed.settings.voltage_offset_constant == 1.8
    assert changed.estimate_source == "stage1_ghi"
    assert base.settings.voltage_offset == "none"  # baseline untouched
    choices = set(scenarios.describe(base, changed)["choice"])
    assert {
        "settings.voltage_offset",
        "estimate_source",
        "volt_watt_counting",
    } <= choices
    with pytest.raises(ValueError):
        scenarios.scenario(base, voltage_tolernce=0.02)
    with pytest.raises(ValueError):
        scenarios.scenario(base, volt_watt_counting="lenient")


def test_offset_moves_both_modes_tests_and_keeps_the_measured_voltage():
    frame = _intervals(
        [
            (254.0, 0.95, 0.0, 1.0),  # below the tolerant Volt-Watt start (255.65 V)
            (242.0, 0.50, 0.0, 0.6),  # Volt-VAr: band includes zero below 243.5 V
        ]
    )
    plain = assess_intervals(frame, SOLAR_ANALYTICS, "estimate")
    offset = assess_intervals(
        frame,
        SOLAR_ANALYTICS.with_changes(
            voltage_offset="constant", voltage_offset_constant=3.0
        ),
        "estimate",
    )
    assert plain["voltage"].tolist() == offset["voltage"].tolist() == [254.0, 242.0]
    assert offset["assessment_voltage"].tolist() == [257.0, 245.0]
    assert scenarios.volt_watt_cells(plain).iloc[0] is None  # not exposed
    assert (
        scenarios.volt_watt_cells(offset).iloc[0] == "A1"
    )  # exposed, above the ceiling
    assert plain.loc[1, "volt_var_zone"] != "A"
    assert offset.loc[1, "volt_var_zone"] == "A"
    assert offset.loc[1, "volt_var_state"] == "nonconformant"  # no Q at 245 V


def test_scaled_offset_grows_with_the_current():
    frame = _intervals([(250.0, 1.0, 0.0, None), (250.0, 0.5, 0.0, None)])
    settings = SOLAR_ANALYTICS.with_changes(
        voltage_offset="scaled_with_current", voltage_offset_at_full_output=3.0
    )
    assessed = assess_intervals(frame, settings, None)
    assert assessed["assessment_voltage"].tolist() == pytest.approx([253.0, 251.5])


def test_counting_rules():
    cells = pandas.Series(
        ["A1"] + ["A3"] * 2 + ["B1"] * 3 + ["B2"] * 4 + ["B3"] * 5 + [None]
    )
    counts = pandas.DataFrame(
        {
            "site_id": [1],
            **{f"n_cell_{c}": [int((cells == c).sum())] for c in scenarios.CELLS},
        }
    )
    expected = {
        "required_response": (3, 6, "not assessable"),  # A1 + B1 = 4 < 10
        "milestone3_ghi": (3, 11, "non-conformant"),  # no minimum
        "all_exposed": (3, 15, "non-conformant"),
        "estimate_only": (1, 4, "not assessable"),
    }
    for rule, (failures, counted, verdict) in expected.items():
        row = scenarios.volt_watt_rule_metrics(counts, rule, 10).iloc[0]
        assert (row["volt_watt_rule_failures"], row["volt_watt_rule_counted"]) == (
            failures,
            counted,
        ), rule
        assert row["volt_watt_rule_verdict"] == verdict, rule
    row = scenarios.volt_watt_rule_metrics(counts, "required_response", 0).iloc[0]
    assert row["volt_watt_rule_verdict"] == "non-conformant"  # 50% failures
    labels = scenarios.counted_as(cells, "milestone3_ghi")
    assert labels.tolist()[:7] == ["failure"] * 3 + ["pass"] * 3 + ["left out"]
    assert pandas.isna(labels.iloc[-1])


def test_milestone3_limit_uses_his_cells():
    frame = _intervals([(254.0, 0.95, 0.0, 1.0)])  # above 253 V, above his limit
    assessed = assess_intervals(frame, SOLAR_ANALYTICS, "estimate")
    assert scenarios.volt_watt_cells(assessed, "milestone3").iloc[0] == "A1"
    assert scenarios.volt_watt_cells(assessed, "ours").iloc[0] is None


def test_changed_intervals_lists_newly_exposed_intervals():
    frame = _intervals([(254.0, 0.95, 0.0, 1.0), (230.0, 0.5, 0.0, 0.5)])
    base = scenarios.baseline(SOLAR_ANALYTICS, None)
    changed = scenarios.scenario(
        base, voltage_offset="constant", voltage_offset_constant=3.0
    )
    first = assess_intervals(frame, base.settings, "estimate")
    second = assess_intervals(frame, changed.settings, "estimate")
    table = scenarios.changed_intervals(first, second, base, changed)
    assert len(table) == 1
    row = table.iloc[0]
    assert row["Volt-Watt counted as baseline"] == "not exposed"
    assert row["Volt-Watt counted as scenario"] == "failure"
    assert row["Volt-Watt cell scenario"] == "A1"


def test_choices_mark_unused_offset_sizes():
    base = scenarios.baseline(SOLAR_ANALYTICS, None)
    changed = scenarios.scenario(
        base, voltage_offset="scaled_with_current", voltage_offset_at_full_output=3.0
    )
    table = scenarios.describe(base, changed).set_index("choice")
    assert table.loc["settings.voltage_offset_at_full_output"].tolist() == [
        "(not used)",
        3.0,
    ]
    assert "settings.voltage_offset_constant" not in table.index  # unused in both
