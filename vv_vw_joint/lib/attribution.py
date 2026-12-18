"""
Curtailment attribution between Volt-VAr and Volt-Watt.
==============================================================================

For one interval, with
    A = available power (capped at the rating),
    C = power circle limit (room left for P inside the rating after the reactive power),
    W = Volt-Watt cap,
    E = min(A, C, W) = expected active power,
the joint loss is A - E. Only one limit can be the lowest, so within one
interval at a fixed voltage the loss is set by one mode. The methods below
split A - E in different ways; all but "each alone" add up to A - E.

Headline (decided 17 Dec 2026):
  binding_limit     the whole loss goes to the limit that sets P
                    (C < W: Volt-VAr; W < C: Volt-Watt; equal: half each).
Reported next to it:
  each alone        what each mode would take if the other were off:
                        Volt-VAr alone  = A - min(A, C_required)
                        Volt-Watt alone = A - min(A, W)
                    with C_required from the curve Q (we cannot observe the
                    reactive power an inverter would have given at another P).
                    overlap = Volt-VAr alone + Volt-Watt alone - joint loss
                    (with C_required), i.e. the part either mode would take.
Sensitivities:
  volt_var_first    Volt-VAr = A - min(A, C); Volt-Watt = min(A, C) - E
  volt_watt_first   Volt-Watt = A - min(A, W); Volt-VAr = min(A, W) - E
  equal_sharing     Shapley values: each mode gets its own share, and the part
                    both would take is split half and half:
                        Volt-VAr  = (A - min(A, C) + min(A, W) - E) / 2
                        Volt-Watt = (A - min(A, W) + min(A, C) - E) / 2

Measured active power P against E (when P is given):
  over_curtailment                   = max(0, E - P)
  should_have_curtailed_but_did_not  = max(0, min(P, A) - E)
  measured_above_available           = max(0, P - A)   (estimate too low)
  Identity: A - P = joint loss + over - should_have_curtailed - measured_above_available.

Limitation (fixed-voltage assumption): every method holds the measured voltage
fixed. In reality Volt-VAr absorption lowers the voltage (so Volt-Watt would
bind harder without it) and Volt-Watt lowering P also lowers the voltage.

No tolerances are used here (decided 16 Dec 2026). Units follow the inputs
(kW, or fractions of the rating). Energy: kW x interval hours.
"""

from __future__ import annotations

import numpy
import pandas

from vv_vw_joint.lib.settings import JointSettings

ATTRIBUTION_METHODS = (
    "binding_limit",
    "volt_var_first",
    "volt_watt_first",
    "equal_sharing",
)
HEADLINE_METHOD = "binding_limit"

_RELATIVE_TIE = 1e-9


def _as_array(values) -> numpy.ndarray:
    return numpy.asarray(values, dtype=float)


def attribute_curtailment(
    available_power,
    circle,
    volt_watt,
    measured_active_power=None,
    circle_for_alone=None,
    rating=1.0,
) -> pandas.DataFrame:
    """
    Split the joint loss of each interval between Volt-VAr and Volt-Watt.

    available_power: A, already capped at the rating (see
        joint_requirement.cap_available_power). NaN where there is no estimate:
        every loss is then NaN.
    circle: C used for the actual-world split (measured or required Q).
    volt_watt: W, the Volt-Watt cap without tolerance.
    measured_active_power: optional P, for over- and under-curtailment.
    circle_for_alone: C used for "each alone" (default: circle). Pass the
        circle with the curve Q here.
    rating: used only to decide when two limits are equal.

    Returns one row per interval; loss columns are named
    <method>_volt_var_loss / <method>_volt_watt_loss.
    """
    # At least one dimension, so a single interval gives a one-row table.
    available = numpy.atleast_1d(_as_array(available_power))
    circle = numpy.atleast_1d(_as_array(circle))
    volt_watt = numpy.atleast_1d(_as_array(volt_watt))
    shape = numpy.broadcast(available, circle, volt_watt).shape
    available, circle, volt_watt = (
        numpy.broadcast_to(values, shape).astype(float)
        for values in (available, circle, volt_watt)
    )
    circle_alone = (
        circle
        if circle_for_alone is None
        else numpy.broadcast_to(_as_array(circle_for_alone), shape).astype(float)
    )
    tie = _RELATIVE_TIE * numpy.broadcast_to(_as_array(rating), shape)

    after_circle = numpy.minimum(available, circle)  # min(A, C)
    after_volt_watt = numpy.minimum(available, volt_watt)  # min(A, W)
    expected = numpy.minimum(after_circle, volt_watt)  # E
    joint_loss = available - expected

    # Headline: the limit that sets P takes the whole loss.
    circle_is_lower = circle < volt_watt - tie
    volt_watt_is_lower = volt_watt < circle - tie
    volt_var_share = numpy.where(
        circle_is_lower, 1.0, numpy.where(volt_watt_is_lower, 0.0, 0.5)
    )
    binding_volt_var = joint_loss * volt_var_share
    binding_volt_watt = joint_loss - binding_volt_var

    # Each mode alone (counterfactual circle with the curve Q).
    volt_var_alone = available - numpy.minimum(available, circle_alone)
    volt_watt_alone = available - after_volt_watt
    joint_loss_alone_world = available - numpy.minimum(
        numpy.minimum(available, circle_alone), volt_watt
    )
    overlap = volt_var_alone + volt_watt_alone - joint_loss_alone_world

    # Sensitivities.
    volt_var_first_volt_var = available - after_circle
    volt_var_first_volt_watt = after_circle - expected
    volt_watt_first_volt_watt = available - after_volt_watt
    volt_watt_first_volt_var = after_volt_watt - expected
    equal_sharing_volt_var = 0.5 * (volt_var_first_volt_var + volt_watt_first_volt_var)
    equal_sharing_volt_watt = 0.5 * (
        volt_watt_first_volt_watt + volt_var_first_volt_watt
    )

    frame = pandas.DataFrame(
        {
            "available_power": available,
            "expected_active_power": expected,
            "joint_loss": joint_loss,
            "binding_limit_volt_var_loss": binding_volt_var,
            "binding_limit_volt_watt_loss": binding_volt_watt,
            "volt_var_alone_loss": volt_var_alone,
            "volt_watt_alone_loss": volt_watt_alone,
            "alone_overlap": overlap,
            "volt_var_first_volt_var_loss": volt_var_first_volt_var,
            "volt_var_first_volt_watt_loss": volt_var_first_volt_watt,
            "volt_watt_first_volt_var_loss": volt_watt_first_volt_var,
            "volt_watt_first_volt_watt_loss": volt_watt_first_volt_watt,
            "equal_sharing_volt_var_loss": equal_sharing_volt_var,
            "equal_sharing_volt_watt_loss": equal_sharing_volt_watt,
        }
    )

    if measured_active_power is not None:
        measured = numpy.broadcast_to(_as_array(measured_active_power), shape).astype(
            float
        )
        frame["measured_active_power"] = measured
        frame["over_curtailment"] = numpy.clip(expected - measured, 0.0, None)
        frame["should_have_curtailed_but_did_not"] = numpy.clip(
            numpy.minimum(measured, available) - expected, 0.0, None
        )
        frame["measured_above_available"] = numpy.clip(measured - available, 0.0, None)
        missing = numpy.isnan(available) | numpy.isnan(measured)
        for column in (
            "over_curtailment",
            "should_have_curtailed_but_did_not",
            "measured_above_available",
        ):
            frame.loc[missing, column] = numpy.nan
    return frame


def attribute_from_requirement(
    requirement: pandas.DataFrame,
    measured_active_power,
    settings: JointSettings,
    rating=1.0,
) -> pandas.DataFrame:
    """
    Attribution for the output of joint_requirement.joint_requirement.

    The actual-world split uses the circle chosen in settings (measured Q by
    default); "each alone" uses the circle with the curve Q. The clipped power
    is carried over so it is always reported next to the curtailment.
    When settings.circle_reactive_power is "both", the required-Q split is
    added with the suffix "_required_reactive_power".
    """
    frame = attribute_curtailment(
        requirement["available_power"].to_numpy(),
        requirement["circle_limit"].to_numpy(),
        requirement["volt_watt_cap"].to_numpy(),
        measured_active_power=measured_active_power,
        circle_for_alone=requirement["circle_limit_required_reactive_power"].to_numpy(),
        rating=rating,
    )
    frame.insert(1, "clipped_power", requirement["clipped_power"].to_numpy())
    if settings.circle_reactive_power == "both":
        required = attribute_curtailment(
            requirement["available_power"].to_numpy(),
            requirement["circle_limit_required_reactive_power"].to_numpy(),
            requirement["volt_watt_cap"].to_numpy(),
            measured_active_power=measured_active_power,
            circle_for_alone=requirement[
                "circle_limit_required_reactive_power"
            ].to_numpy(),
            rating=rating,
        )
        keep = [
            column
            for column in required.columns
            if column.endswith("_loss")
            or column
            in (
                "expected_active_power",
                "joint_loss",
                "over_curtailment",
                "should_have_curtailed_but_did_not",
            )
        ]
        for column in keep:
            frame[f"{column}_required_reactive_power"] = required[column].to_numpy()
    frame.index = requirement.index
    return frame


def power_to_energy_kwh(power_kw, settings: JointSettings):
    """Energy in kWh for interval powers in kW (power x interval hours)."""
    return _as_array(power_kw) * settings.interval_hours


def energy_totals_kwh(
    attribution: pandas.DataFrame, settings: JointSettings
) -> pandas.Series:
    """
    Total energy (kWh) for every loss column, plus clipped power, over the
    intervals given (NaN intervals are skipped), and the number of intervals
    with an available-power estimate.
    """
    columns = [
        column
        for column in attribution.columns
        if column.endswith("_loss")
        or column.startswith("joint_loss")
        or column.startswith("alone_overlap")
        or column.startswith("over_curtailment")
        or column.startswith("should_have_curtailed_but_did_not")
        or column in ("clipped_power", "measured_above_available")
    ]
    totals = attribution[columns].sum(skipna=True) * settings.interval_hours
    totals["intervals_with_estimate"] = float(
        attribution["available_power"].notna().sum()
    )
    totals["intervals_total"] = float(len(attribution))
    return totals
