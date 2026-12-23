"""
Joint requirement against the reference cases (no data needed).

1. Every row of bms_sa_review/shared/full_tolerance_binding_requirement_examples.xlsx:
   the accepted band with all three tolerances and with the Q tolerance only.
   The xlsx rounds to 0.1 point, so the model may differ by up to 0.05 point.
2. AS/NZS 4777.2:2020 Table G.2: curve Q, expected P and the binding limit
   (the table rounds to whole percent: 0.5 point allowed), and note a.
3. The pieces: clipping, the circle with measured vs required Q, the expected
   P without an estimate, missing estimates, settings.
"""

import math

import numpy
import pytest

from vv_vw_joint.lib.joint_requirement import (
    cap_available_power,
    circle_limit,
    crossover_voltage,
    joint_requirement,
    requirement_voltage,
)
from vv_vw_joint.lib.reference_cases import (
    TABLE_G2_NOTE_A_VOLTAGES,
    compare_measured_reactive_power_examples,
    compare_with_examples,
    compare_with_table_g2,
    operating_surface,
)
from vv_vw_joint.lib.settings import (
    NO_TOLERANCE,
    OEM_INVERTER,
    SOLAR_ANALYTICS,
    JointSettings,
)

XLSX_ROUNDING = 0.05 + 1e-6  # percentage points
TABLE_G2_ROUNDING = 0.5 + 1e-6  # percentage points

pytest.importorskip("openpyxl")
EXAMPLES = compare_with_examples(SOLAR_ANALYTICS)
TABLE_G2 = compare_with_table_g2(NO_TOLERANCE)


# ---------------------------------------------------------------------------
# 1. xlsx examples
# ---------------------------------------------------------------------------
def test_xlsx_has_every_example():
    assert len(EXAMPLES) == 18
    assert EXAMPLES["volt_watt_case"].sum() == 1


@pytest.mark.parametrize(
    "row",
    EXAMPLES.to_dict("records"),
    ids=lambda row: f"{row['voltage']}V-{row['active_power']}",
)
@pytest.mark.parametrize("label", ["all_tolerances", "reactive_tolerance_only"])
def test_xlsx_band(row, label):
    assert abs(row[f"{label}_low_difference"]) <= XLSX_ROUNDING
    assert abs(row[f"{label}_high_difference"]) <= XLSX_ROUNDING


def test_volt_watt_case_band_at_measured_power_is_the_counter_example():
    """258 V, 75% available: at measured P (Volt-Watt did not act) the band is [48.3, 64.0]."""
    requirement = joint_requirement(258.0, 0.75, 0.0, 1.0, SOLAR_ANALYTICS, 0.75).iloc[
        0
    ]
    assert -100 * requirement["volt_var_band_upper_measured_power"] == pytest.approx(
        48.333, abs=0.01
    )
    assert -100 * requirement["volt_var_band_upper_expected_power"] == pytest.approx(
        40.0, abs=0.01
    )
    assert requirement["expected_active_power"] == pytest.approx(
        1 - (0.8 / 7) * 5, abs=1e-9
    )
    assert requirement["binding_limit"] == "volt_watt"
    assert bool(requirement["volt_watt_changed_volt_var_band"])


# ---------------------------------------------------------------------------
# 2. Table G.2
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "row", TABLE_G2.to_dict("records"), ids=lambda row: f"{row['voltage']}V"
)
def test_table_g2_row(row):
    assert (
        abs(row["model_reactive_power_percent"] - row["table_reactive_power_percent"])
        <= TABLE_G2_ROUNDING
    )
    assert (
        abs(row["model_active_power_percent"] - row["table_active_power_percent"])
        <= TABLE_G2_ROUNDING
    )
    assert row["model_binding_limit"] == row["table_binding_limit"]


@pytest.mark.parametrize("voltage", TABLE_G2_NOTE_A_VOLTAGES)
def test_table_g2_note_a_accepts_figure_2_1_minimum(voltage):
    """At the expected P (below 60%), anything from 44% to the curve (60%) is accepted."""
    row = TABLE_G2.loc[TABLE_G2["voltage"] == voltage].iloc[0]
    assert row["accepted_absorption_low_percent"] == pytest.approx(44.0, abs=1e-6)
    assert row["accepted_absorption_high_percent"] == pytest.approx(60.0, abs=1e-6)


def test_crossover_voltage():
    assert crossover_voltage() == pytest.approx(254.01, abs=0.01)


# ---------------------------------------------------------------------------
# 3. Pieces
# ---------------------------------------------------------------------------
def test_clipping_is_kept_separate():
    available_power, clipped_power = cap_available_power(
        [5.5, 4.0, numpy.nan, -0.1], 5.0
    )
    numpy.testing.assert_allclose(available_power, [5.0, 4.0, numpy.nan, 0.0])
    numpy.testing.assert_allclose(clipped_power, [0.5, 0.0, numpy.nan, 0.0])


def test_circle_with_measured_and_required_reactive_power():
    """250.8 V: curve asks 36% -> 93.3%; an inverter absorbing 50% leaves 86.6%."""
    requirement = joint_requirement(250.8, 1.0, -0.5, 1.0, NO_TOLERANCE, 1.0).iloc[0]
    assert requirement["circle_limit_required_reactive_power"] == pytest.approx(
        math.sqrt(1 - 0.36**2)
    )
    assert requirement["circle_limit_measured_reactive_power"] == pytest.approx(
        math.sqrt(1 - 0.5**2)
    )
    assert requirement["expected_active_power"] == pytest.approx(math.sqrt(1 - 0.5**2))
    assert requirement[
        "expected_active_power_required_reactive_power"
    ] == pytest.approx(math.sqrt(1 - 0.36**2))
    required_settings = NO_TOLERANCE.with_changes(circle_reactive_power="required")
    required = joint_requirement(250.8, 1.0, -0.5, 1.0, required_settings, 1.0).iloc[0]
    assert required["expected_active_power"] == pytest.approx(math.sqrt(1 - 0.36**2))


def test_missing_estimate_gives_unknown_binding_and_uses_measured_power():
    requirement = joint_requirement(258.0, 0.75, -0.6, 1.0, SOLAR_ANALYTICS).iloc[0]
    assert math.isnan(requirement["expected_active_power"])
    assert requirement["binding_limit"] == "unknown"
    assert requirement["expected_active_power_without_estimate"] == pytest.approx(
        1 - (0.8 / 7) * 5
    )


def test_units_follow_the_rating():
    """Same answer in kW for a 5 kW rating as in fractions x 5."""
    in_kilowatts = joint_requirement(254.4, 4.5, -2.4, 5.0, NO_TOLERANCE, 5.0).iloc[0]
    in_fractions = joint_requirement(254.4, 0.9, -0.48, 1.0, NO_TOLERANCE, 1.0).iloc[0]
    for column in (
        "volt_var_curve",
        "volt_watt_cap",
        "circle_limit",
        "expected_active_power",
    ):
        assert in_kilowatts[column] == pytest.approx(5.0 * in_fractions[column])


def test_vectorised_matches_scalar():
    voltages = numpy.array([241.0, 250.8, 254.4, 258.0])
    frame = joint_requirement(voltages, 0.8, -0.3, 1.0, SOLAR_ANALYTICS, 0.95)
    for index, voltage in enumerate(voltages):
        single = joint_requirement(voltage, 0.8, -0.3, 1.0, SOLAR_ANALYTICS, 0.95).iloc[
            0
        ]
        assert frame.iloc[index]["expected_active_power"] == pytest.approx(
            single["expected_active_power"]
        )
        assert frame.iloc[index]["volt_var_band_lower_measured_power"] == pytest.approx(
            single["volt_var_band_lower_measured_power"]
        )


def test_volt_watt_ceiling_starts_where_expected():
    """Exposed above 255.65 V with V and P tolerances, above 253.35 V with P tolerance only."""
    below, above = joint_requirement([255.6, 255.7], 0.5, 0.0, 1.0, SOLAR_ANALYTICS)[
        "volt_watt_exposed"
    ]
    assert (not below) and above
    below, above = joint_requirement([253.3, 253.4], 0.5, 0.0, 1.0, OEM_INVERTER)[
        "volt_watt_exposed"
    ]
    assert (not below) and above


def test_terminal_voltage_offset_forms():
    scaled = NO_TOLERANCE.with_changes(voltage_offset="scaled_with_current")
    # default 4.6 V at full output (2% of 230 V); half the current -> half the rise
    assert float(requirement_voltage(250.0, 1.0, 0.0, 1.0, scaled)) == pytest.approx(
        254.6
    )
    assert float(requirement_voltage(250.0, 0.3, 0.4, 1.0, scaled)) == pytest.approx(
        252.3
    )
    constant = NO_TOLERANCE.with_changes(
        voltage_offset="constant", voltage_offset_constant=1.8
    )
    assert float(requirement_voltage(250.0, 0.0, 0.0, 1.0, constant)) == pytest.approx(
        251.8
    )
    assert float(requirement_voltage(250.0, 1.0, 0.0, 1.0, NO_TOLERANCE)) == 250.0
    with pytest.raises(ValueError):
        NO_TOLERANCE.with_changes(voltage_offset="sideways")


def test_circle_never_negative():
    assert float(circle_limit(1.2, 1.0)) == 0.0


def test_settings_validation():
    with pytest.raises(ValueError):
        SOLAR_ANALYTICS.with_changes(rating_basis="nameplate")
    with pytest.raises(ValueError):
        SOLAR_ANALYTICS.with_changes(reactive_power_tolerance=0.5)
    with pytest.raises(ValueError):
        SOLAR_ANALYTICS.with_changes(exclude_export_limited_sites="some")
    assert OEM_INVERTER.voltage_tolerance == 0.0
    assert isinstance(SOLAR_ANALYTICS.with_changes(rating_basis="s_99"), JointSettings)


# ---------------------------------------------------------------------------
# 4. Measured reactive power moves the switch-over point
# ---------------------------------------------------------------------------
HAND_ROUNDING = 0.05 + 1e-6  # the hand values are rounded to 0.1 point


@pytest.mark.parametrize(
    "row",
    compare_measured_reactive_power_examples().to_dict("records"),
    ids=lambda row: f"{row['voltage']}V-Q{row['measured_reactive_power']}",
)
def test_measured_reactive_power_example(row):
    assert (
        abs(row["model_volt_var_ceiling_percent"] - row["volt_var_ceiling_percent"])
        <= HAND_ROUNDING
    )
    assert (
        abs(row["model_volt_watt_ceiling_percent"] - row["volt_watt_ceiling_percent"])
        <= HAND_ROUNDING
    )
    assert row["model_binding_limit"] == row["binding_limit"]


def test_operating_surface_is_the_lowest_limit():
    surface = operating_surface(voltage_steps=24, reactive_steps=17)
    maximum = surface["maximum_active_power_percent"]
    assert maximum.shape == (17, 24)
    assert (maximum <= 100.0 + 1e-9).all() and (maximum >= 0.0).all()
    # At 0 Q and below 253 V nothing limits P: the sun (100%) sets it.
    column = numpy.argmin(numpy.abs(surface["voltage"][0] - 245.0))
    row = numpy.argmin(numpy.abs(surface["reactive_power_percent"][:, 0] - 0.0))
    assert maximum[row, column] == pytest.approx(100.0)
    assert surface["binding_limit"][row, column] == "none"


def test_band_given_volt_watt_ignores_the_estimate_and_the_circle():
    """
    The band "given Volt-Watt" is read at min(measured P, Volt-Watt cap): an
    estimate above measured P, or a circle below it, must not move it.
    """
    # 250 V, no Volt-Watt (cap 100%), estimate well above measured P.
    no_volt_watt = joint_requirement(250.0, 0.5, -0.30, 1.0, SOLAR_ANALYTICS, 0.9).iloc[
        0
    ]
    assert no_volt_watt["active_power_given_volt_watt"] == pytest.approx(0.5)
    assert not no_volt_watt["volt_watt_changed_volt_var_band"]
    # 258 V, measured P above the cap: the band moves to the cap.
    above_cap = joint_requirement(258.0, 0.75, 0.0, 1.0, SOLAR_ANALYTICS).iloc[0]
    assert above_cap["active_power_given_volt_watt"] == pytest.approx(1 - (0.8 / 7) * 5)
    assert above_cap["volt_watt_changed_volt_var_band"]
