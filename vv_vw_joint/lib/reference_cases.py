"""
Reference cases the joint model must reproduce (used by the tests and notebook 01).
==============================================================================

1. The agreed Volt-VAr worked examples, from the repository file
   bms_sa_review/shared/full_tolerance_binding_requirement_examples.xlsx
   ("Full tolerance (Q, P, V)" sheet). Each row gives:
     - the accepted Volt-VAr band with all three tolerances (Q 4%, P 4%,
       V 2.3 V), in % of the rating, absorption positive;
     - the band with the Q tolerance only (in the Notes column).
   One row ("75% available (down to 42.9%)") is the Volt-Watt case: 75% is
   available, Volt-Watt lowers P to 42.9% at 258 V, and the band is read at
   the lowered P. The next row (258 V, 75%) is the counter-example where
   Volt-Watt did not act.

2. AS/NZS 4777.2:2020 Appendix G, Table G.2 (standard page 81): the combined
   Volt-VAr and Volt-Watt type test, with the inverter at 100% output. Each
   row gives the typical reactive power and the expected active power
   (Australia A), rounded to whole percent. Note a (on the 258 V and 259 V
   rows): reactive power that meets or exceeds the Figure 2.1 minimum
   capability is acceptable. Rows repeated on the way down are listed once.

3. Curtailment attribution examples worked out on 16 Dec 2026 (rating 1,
   curve Q, no tolerances), rounded to 0.1 point.
"""

from __future__ import annotations

import re

import numpy
import pandas

from vv_vw_joint.lib import _paths
from vv_vw_joint.lib.attribution import attribute_curtailment
from vv_vw_joint.lib.joint_requirement import joint_requirement
from vv_vw_joint.lib.settings import NO_TOLERANCE, SOLAR_ANALYTICS, JointSettings

#: Volt-Watt case in the xlsx: the P cell holds this text instead of a number.
_VOLT_WATT_CASE_TEXT = "available"

# Table G.2 (V, typical Q %, expected P %, limit that sets P in our model).
# At 217.4 V the table rounds P to 100%; the model gives 99.6% (circle).
TABLE_G2 = pandas.DataFrame(
    [
        (240.0, 0, 100, "none"),
        (243.6, -12, 99, "circle"),
        (247.2, -24, 97, "circle"),
        (250.8, -36, 93, "circle"),
        (254.4, -48, 84, "volt_watt"),
        (258.0, -60, 43, "volt_watt"),
        (259.0, -60, 31, "volt_watt"),
        (220.0, 0, 100, "none"),
        (217.4, 9, 100, "circle"),
        (214.8, 18, 98, "circle"),
        (212.2, 26, 96, "circle"),
        (209.6, 35, 94, "circle"),
        (207.0, 44, 90, "circle"),
    ],
    columns=[
        "voltage",
        "typical_reactive_power_percent",
        "expected_active_power_percent",
        "binding_limit",
    ],
)
#: Rows carrying note a (Figure 2.1 minimum capability accepted).
TABLE_G2_NOTE_A_VOLTAGES = (258.0, 259.0)

# Attribution examples (V, available %, then the losses in % of the rating).
ATTRIBUTION_EXAMPLES = pandas.DataFrame(
    [
        (250.0, 100, 5.7, 0.0, 5.7, 0.0, 5.7),
        (253.5, 100, 10.7, 0.0, 10.7, 5.7, 10.7),
        (253.5, 92, 2.7, 0.0, 2.7, 0.0, 2.7),
        (254.4, 100, 0.0, 16.0, 12.3, 16.0, 16.0),
        (254.4, 86, 0.0, 2.0, 0.0, 2.0, 2.0),
        (256.0, 100, 0.0, 34.3, 15.4, 34.3, 34.3),
        (258.0, 95, 0.0, 52.1, 15.0, 52.1, 52.1),
        (258.0, 75, 0.0, 32.1, 0.0, 32.1, 32.1),
    ],
    columns=[
        "voltage",
        "available_percent",
        "binding_limit_volt_var_percent",
        "binding_limit_volt_watt_percent",
        "volt_var_alone_percent",
        "volt_watt_alone_percent",
        "joint_loss_percent",
    ],
)


# Measured reactive power moves the switch-over point (full sun, rating 1).
# The textbook crossover (254.0 V) holds only when Q is on the curve.
MEASURED_REACTIVE_POWER_EXAMPLES = pandas.DataFrame(
    [
        (
            253.5,
            -0.45,
            89.3,
            94.3,
            "circle",
            "on the curve: Volt-VAr, as in the textbook",
        ),
        (
            253.5,
            -0.20,
            98.0,
            94.3,
            "volt_watt",
            "too little: Volt-Watt, even though below 254 V",
        ),
        (
            254.5,
            -0.60,
            80.0,
            82.9,
            "circle",
            "too much: Volt-VAr, even though above 254 V",
        ),
    ],
    columns=[
        "voltage",
        "measured_reactive_power",
        "volt_var_ceiling_percent",
        "volt_watt_ceiling_percent",
        "binding_limit",
        "description",
    ],
)


# ---------------------------------------------------------------------------
# 1. The xlsx examples
# ---------------------------------------------------------------------------
def _two_numbers(text: str) -> tuple[float, float]:
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(numbers[0]), float(numbers[1])


def binding_requirement_examples(path=None) -> pandas.DataFrame:
    """
    The rows of the repository xlsx, one per example:
      voltage, active_power (fraction of the rating; for the Volt-Watt case,
      the available power), volt_watt_case (bool),
      band_all_tolerances_low / _high (% absorption, Q, P and V tolerances),
      band_reactive_tolerance_only_low / _high (% absorption, Q tolerance only),
      binding_requirement (label in the xlsx).
    """
    import openpyxl

    workbook = openpyxl.load_workbook(
        path or _paths.BINDING_REQUIREMENT_EXAMPLES_XLSX, data_only=True
    )
    sheet = workbook.worksheets[0]
    rows = []
    for row in sheet.iter_rows(values_only=True):
        voltage_cell, power_cell = row[1], row[2]
        band_cell, notes_cell = row[7], row[8]
        if not (isinstance(voltage_cell, str) and voltage_cell.strip().endswith(" V")):
            continue
        if not (isinstance(band_cell, str) and band_cell.strip().startswith("[")):
            continue
        volt_watt_case = (
            isinstance(power_cell, str) and _VOLT_WATT_CASE_TEXT in power_cell
        )
        if volt_watt_case:
            active_power = float(re.findall(r"\d+(?:\.\d+)?", power_cell)[0]) / 100.0
        else:
            active_power = float(power_cell)
        all_low, all_high = _two_numbers(band_cell)
        reactive_only_text = str(notes_cell).split("Q tolerance only:")[1]
        reactive_low, reactive_high = _two_numbers(reactive_only_text)
        rows.append(
            {
                "voltage": float(voltage_cell.replace("V", "").strip()),
                "active_power": active_power,
                "volt_watt_case": volt_watt_case,
                "band_all_tolerances_low": all_low,
                "band_all_tolerances_high": all_high,
                "band_reactive_tolerance_only_low": reactive_low,
                "band_reactive_tolerance_only_high": reactive_high,
                "binding_requirement": row[6],
            }
        )
    return pandas.DataFrame(rows)


def _band_in_absorption_percent(lower_signed, upper_signed):
    """Signed band (generator convention) -> [low, high] in % absorption."""
    return -100.0 * upper_signed, -100.0 * lower_signed


def compare_with_examples(
    settings: JointSettings = SOLAR_ANALYTICS,
) -> pandas.DataFrame:
    """
    Model bands next to the xlsx bands, for every example.

    Measured P is the xlsx P. For the Volt-Watt case the xlsx P is the
    available power: the model gets it as the estimate (measured P = available,
    as if Volt-Watt had not acted), and the band at the EXPECTED P is the one
    to compare. Every other row compares the band at the measured P.
    Columns *_difference are model minus xlsx, in percentage points.
    """
    examples = binding_requirement_examples()
    reactive_only = settings.with_changes(
        active_power_tolerance=0.0, voltage_tolerance=0.0
    )
    rows = []
    for example in examples.itertuples(index=False):
        estimate = example.active_power if example.volt_watt_case else None
        band_side = "expected_power" if example.volt_watt_case else "measured_power"
        result = {}
        for label, chosen in (
            ("all_tolerances", settings),
            ("reactive_tolerance_only", reactive_only),
        ):
            requirement = joint_requirement(
                example.voltage, example.active_power, 0.0, 1.0, chosen, estimate
            ).iloc[0]
            low, high = _band_in_absorption_percent(
                requirement[f"volt_var_band_lower_{band_side}"],
                requirement[f"volt_var_band_upper_{band_side}"],
            )
            result[f"model_{label}_low"] = low
            result[f"model_{label}_high"] = high
            result[f"{label}_low_difference"] = low - getattr(
                example, f"band_{label}_low"
            )
            result[f"{label}_high_difference"] = high - getattr(
                example, f"band_{label}_high"
            )
        rows.append({**example._asdict(), **result})
    return pandas.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Table G.2
# ---------------------------------------------------------------------------
def compare_with_table_g2(settings: JointSettings = NO_TOLERANCE) -> pandas.DataFrame:
    """
    Model values next to Table G.2: curve Q, expected P and the limit that sets
    P (available power 100%, reactive power = the curve, no tolerances), and
    for the note a rows the accepted band at the expected P.
    """
    rows = []
    for row in TABLE_G2.itertuples(index=False):
        curve_value = float(
            joint_requirement(row.voltage, 1.0, 0.0, 1.0, settings).iloc[0][
                "volt_var_curve"
            ]
        )
        requirement = joint_requirement(
            row.voltage, 1.0, curve_value, 1.0, settings, available_power_estimate=1.0
        ).iloc[0]
        low, high = _band_in_absorption_percent(
            requirement["volt_var_band_lower_expected_power"],
            requirement["volt_var_band_upper_expected_power"],
        )
        rows.append(
            {
                "voltage": row.voltage,
                "table_reactive_power_percent": row.typical_reactive_power_percent,
                "model_reactive_power_percent": 100.0 * curve_value,
                "table_active_power_percent": row.expected_active_power_percent,
                "model_active_power_percent": 100.0
                * requirement["expected_active_power"],
                "table_binding_limit": row.binding_limit,
                "model_binding_limit": requirement["binding_limit"],
                "note_a": row.voltage in TABLE_G2_NOTE_A_VOLTAGES,
                "accepted_absorption_low_percent": low,
                "accepted_absorption_high_percent": high,
            }
        )
    return pandas.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Attribution examples
# ---------------------------------------------------------------------------
def attribution_example_table(
    settings: JointSettings = NO_TOLERANCE,
) -> pandas.DataFrame:
    """
    Every attribution method for the worked examples (rating 1, reactive
    power = the curve, so measured and required Q give the same circle), in %
    of the rating, next to the hand-worked values.
    """
    rows = []
    for row in ATTRIBUTION_EXAMPLES.itertuples(index=False):
        available = row.available_percent / 100.0
        curve_value = float(
            joint_requirement(row.voltage, available, 0.0, 1.0, settings).iloc[0][
                "volt_var_curve"
            ]
        )
        requirement = joint_requirement(
            row.voltage,
            available,
            curve_value,
            1.0,
            settings,
            available_power_estimate=available,
        ).iloc[0]
        attribution = attribute_curtailment(
            requirement["available_power"],
            requirement["circle_limit"],
            requirement["volt_watt_cap"],
            circle_for_alone=requirement["circle_limit_required_reactive_power"],
        ).iloc[0]
        model = {
            f"model_{column.replace('_loss', '')}_percent": 100.0 * attribution[column]
            for column in attribution.index
            if column.endswith("_loss") or column in ("joint_loss", "alone_overlap")
        }
        rows.append(
            {
                **row._asdict(),
                "model_expected_active_power_percent": 100.0
                * attribution["expected_active_power"],
                "model_binding_limit": requirement["binding_limit"],
                **model,
            }
        )
    return pandas.DataFrame(rows)


def limits_against_voltage(
    available_percent: float = 100.0,
    lowest_voltage: float = 238.0,
    highest_voltage: float = 261.0,
    steps: int = 461,
) -> pandas.DataFrame:
    """
    Over a voltage sweep (rating 1, no tolerances, reactive power on the curve):
    the Volt-VAr curve, the accepted reactive power at the expected P (the
    Figure 2.1 minimum can lower it when Volt-Watt lowers P), the circle, the
    Volt-Watt cap, the expected P and the binding limit.
    """
    voltage = numpy.linspace(lowest_voltage, highest_voltage, steps)
    curve = joint_requirement(voltage, 0.0, 0.0, 1.0, NO_TOLERANCE)[
        "volt_var_curve"
    ].to_numpy()
    requirement = joint_requirement(
        voltage,
        available_percent / 100.0,
        curve,
        1.0,
        NO_TOLERANCE,
        available_power_estimate=available_percent / 100.0,
    )
    limits = pandas.DataFrame(
        {
            "voltage": voltage,
            "volt_var_curve_percent": 100.0 * curve,
            # Signed band (generator convention): lower = most absorption, upper = least.
            "accepted_reactive_power_lower_percent": 100.0
            * requirement["volt_var_band_lower_expected_power"],
            "accepted_reactive_power_upper_percent": 100.0
            * requirement["volt_var_band_upper_expected_power"],
            "circle_limit_percent": 100.0 * requirement["circle_limit"],
            "volt_watt_cap_percent": 100.0 * requirement["volt_watt_cap"],
            "expected_active_power_percent": 100.0
            * requirement["expected_active_power"],
            "binding_limit": requirement["binding_limit"],
        }
    )
    limits.attrs["available_percent"] = available_percent
    return limits


def compare_measured_reactive_power_examples(
    settings: JointSettings = NO_TOLERANCE,
) -> pandas.DataFrame:
    """
    The three measured-Q examples: model ceilings and binding limit next to the
    hand values (full sun, rating 1, circle with the measured Q).
    """
    rows = []
    for row in MEASURED_REACTIVE_POWER_EXAMPLES.itertuples(index=False):
        requirement = joint_requirement(
            row.voltage,
            1.0,
            row.measured_reactive_power,
            1.0,
            settings,
            available_power_estimate=1.0,
        ).iloc[0]
        rows.append(
            {
                **row._asdict(),
                "model_volt_var_ceiling_percent": 100.0
                * requirement["circle_limit_measured_reactive_power"],
                "model_volt_watt_ceiling_percent": 100.0 * requirement["volt_watt_cap"],
                "model_binding_limit": requirement["binding_limit"],
                "model_curve_reactive_power_percent": 100.0
                * requirement["volt_var_curve"],
            }
        )
    return pandas.DataFrame(rows)


def operating_surface(
    available_percent: float = 100.0,
    lowest_voltage: float = 238.0,
    highest_voltage: float = 261.0,
    voltage_steps: int = 93,
    lowest_reactive_percent: float = -70.0,
    highest_reactive_percent: float = 10.0,
    reactive_steps: int = 81,
) -> dict:
    """
    Highest active power allowed for ANY reactive power at each voltage
    (rating 1, no tolerances):
        P_max(V, Q) = min(available, sqrt(100^2 - Q^2), Volt-Watt cap(V))
    and which of the three sets it. Returns a dict of 2-D arrays
    (voltage, reactive_power_percent, maximum_active_power_percent, binding_limit),
    for plots.plot_operating_surface. The inverter's own path (Q on the curve)
    is limits_against_voltage().
    """
    voltage_values = numpy.linspace(lowest_voltage, highest_voltage, voltage_steps)
    reactive_values = numpy.linspace(
        lowest_reactive_percent, highest_reactive_percent, reactive_steps
    )
    voltage, reactive_percent = numpy.meshgrid(voltage_values, reactive_values)
    flat = joint_requirement(
        voltage.ravel(),
        available_percent / 100.0,
        reactive_percent.ravel() / 100.0,
        1.0,
        NO_TOLERANCE,
        available_power_estimate=available_percent / 100.0,
    )
    shape = voltage.shape
    return {
        "voltage": voltage,
        "reactive_power_percent": reactive_percent,
        "maximum_active_power_percent": 100.0
        * flat["expected_active_power"].to_numpy().reshape(shape),
        "binding_limit": flat["binding_limit"].to_numpy().reshape(shape),
        "available_percent": available_percent,
    }
