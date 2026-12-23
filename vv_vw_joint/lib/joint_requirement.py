"""
Joint Volt-VAr / Volt-Watt requirement for each interval.
==============================================================================

When both modes run at once (AS/NZS 4777.2:2020 Cl. 3.3.2.1, same priority level
in Table 2.6), the active power an inverter should deliver is the lowest of
three limits:

    expected active power = min(available power, power circle limit, Volt-Watt cap)

  - available power: what the sun allows (an estimate, e.g. the GHI model),
    capped at the rating. Anything above the rating is clipping, not
    curtailment, and is kept in its own column (`clipped_power`).
  - power circle limit: the room left for active power inside the rating once the
    reactive power is delivered, sqrt(rating^2 - Q^2) (reactive power priority,
    Cl. 3.3.2.3).
  - Volt-Watt cap: the Volt-Watt curve at the voltage (Table 3.6, Australia A:
    100% at 253 V down to 20% at 260 V).

Why the circle uses the curve Q and Figure 2.1 never enters it: below 80% P the
curve (at most 60% Q) always fits the circle, sqrt(1 - 0.6^2) = 0.8; above 80% P
Figure 2.1 gives no relaxation, so the full curve is required. The circle can
only limit P above 80%, where the full curve applies.

What is used where:
  - The requirement for curtailment uses the measured (or requirement) voltage
    and NO tolerances.
  - The conformance bands (Volt-VAr band, Volt-Watt ceiling) use the tolerances
    in the settings, through the shared rules in bms_sa_review/shared.

Every rule is imported from bms_sa_review/shared/as4777_curves.py; nothing is
copied. Inputs can be scalars or arrays. Units follow `rating` (kW / kvar when
the rating is in kW; fractions when the rating is 1). Generator convention:
+Q supplying, -Q absorbing; P positive when generating.
"""

from __future__ import annotations

import numpy
import pandas
from shared.as4777_curves import (
    vvar_band,
    vvar_required_q_np,
    vvar_zone,
    vw_ceiling,
    vw_exposed,
)

from vv_vw_joint.lib import _paths  # noqa: F401  (puts bms_sa_review on sys.path)
from vv_vw_joint.lib.settings import JointSettings

#: Labels of the limit that sets the expected active power.
BINDING_LIMIT_LABELS = (
    "none",  # available power is below both limits: nothing curtailed
    "circle",  # the rating circle (Volt-VAr) sets P
    "volt_watt",  # the Volt-Watt cap sets P
    "circle_and_volt_watt",  # both limits are equal and below available power
    "unknown",  # no available-power estimate
)

_RELATIVE_TIE = 1e-9  # two limits closer than this x rating count as equal


def _as_array(values) -> numpy.ndarray:
    return numpy.asarray(values, dtype=float)


# ---------------------------------------------------------------------------
# 1. The three limits
# ---------------------------------------------------------------------------
def requirement_voltage(
    voltage, active_power, reactive_power, rating, settings: JointSettings
):
    """
    Voltage the requirement is evaluated at.

    The measured voltage, or the estimated voltage at the inverter terminals
    (settings.voltage_offset):
      "scaled_with_current": measured V + voltage_offset_at_full_output x
                             (apparent power / rating), the AS/NZS 4777.1:2024
                             Cl. 3.3.3 form (rise proportional to the current);
      "constant":            measured V + voltage_offset_constant.
    joint_state.assess_intervals applies it once, before every test.
    """
    voltage = _as_array(voltage)
    if settings.voltage_offset == "constant":
        return voltage + settings.voltage_offset_constant
    if settings.voltage_offset == "scaled_with_current":
        apparent_power = numpy.hypot(_as_array(active_power), _as_array(reactive_power))
        loading = numpy.clip(apparent_power / _as_array(rating), 0.0, None)
        return voltage + settings.voltage_offset_at_full_output * loading
    return voltage


def volt_var_curve(voltage, rating):
    """Reactive power the Volt-VAr curve asks for (Table 3.7, Australia A), signed."""
    return vvar_required_q_np(voltage, rating)


def volt_watt_cap(voltage, rating):
    """Highest active power the Volt-Watt curve allows (Table 3.6), no tolerance."""
    return vw_ceiling(voltage, rating, p_tol=0.0, v_tol=0.0)


def circle_limit(reactive_power, rating):
    """Room left for active power inside the rating: sqrt(rating^2 - Q^2), never negative."""
    reactive_power = _as_array(reactive_power)
    rating = _as_array(rating)
    with numpy.errstate(invalid="ignore"):
        return numpy.sqrt(numpy.clip(rating**2 - reactive_power**2, 0.0, None))


def cap_available_power(available_power_estimate, rating):
    """
    Available power capped at the rating, and the clipped part.

    Returns (available_power, clipped_power):
      available_power = estimate limited to [0, rating]
      clipped_power   = estimate - rating where the estimate is above the rating
    The clipped part is inverter clipping (it happens at any voltage), not
    Volt-VAr or Volt-Watt curtailment. Missing estimates stay missing.
    """
    estimate = _as_array(available_power_estimate)
    rating = _as_array(rating)
    with numpy.errstate(invalid="ignore"):
        available_power = numpy.clip(estimate, 0.0, rating)
        clipped_power = numpy.clip(estimate - rating, 0.0, None)
    available_power = numpy.where(numpy.isnan(estimate), numpy.nan, available_power)
    clipped_power = numpy.where(numpy.isnan(estimate), numpy.nan, clipped_power)
    return available_power, clipped_power


def binding_limit(available_power, circle, volt_watt, rating):
    """
    Which limit sets the expected active power (labels in BINDING_LIMIT_LABELS).

    "none" when the available power is at or below both limits (nothing is
    curtailed); "unknown" when the available power is missing.
    """
    available_power = _as_array(available_power)
    circle = _as_array(circle)
    volt_watt = _as_array(volt_watt)
    tie = _RELATIVE_TIE * _as_array(rating)
    lowest_limit = numpy.minimum(circle, volt_watt)
    with numpy.errstate(invalid="ignore"):
        labels = numpy.select(
            [
                numpy.isnan(available_power),
                available_power <= lowest_limit + tie,
                numpy.abs(circle - volt_watt) <= tie,
                circle < volt_watt,
            ],
            ["unknown", "none", "circle_and_volt_watt", "circle"],
            default="volt_watt",
        )
    return labels.astype(object)


# ---------------------------------------------------------------------------
# 2. Everything for one table of intervals
# ---------------------------------------------------------------------------
def joint_requirement(
    voltage,
    active_power,
    reactive_power,
    rating,
    settings: JointSettings,
    available_power_estimate=None,
) -> pandas.DataFrame:
    """
    The joint requirement for each interval, one row per input interval.

    Inputs (scalars or arrays of the same length): measured voltage, active
    power and reactive power, the rating (in the basis chosen in settings),
    and optionally an available-power estimate (NaN where missing).

    Columns returned:
      requirement_voltage                      V used for the requirement
      volt_var_curve                           Q the curve asks for (signed)
      volt_watt_cap                            Volt-Watt curve, no tolerance
      circle_limit_measured_reactive_power     sqrt(rating^2 - measured Q^2)
      circle_limit_required_reactive_power     sqrt(rating^2 - curve Q^2)
      circle_limit                             the one chosen in settings
                                               ("both" -> measured)
      available_power_estimate                 the estimate as given
      available_power                          estimate capped at the rating
      clipped_power                            estimate above the rating
      expected_active_power                    min(available, circle, cap)
      expected_active_power_required_reactive_power   same, with the curve Q
      expected_active_power_without_estimate   min(measured P, circle, cap):
                                               what P should be if the inverter
                                               had no more sun than it used
      binding_limit                            which limit sets expected P
      binding_limit_required_reactive_power    same, with the curve Q
      volt_var_zone                            A/B/C/D (shared rules, tolerances)
      volt_var_band_lower_measured_power       accepted Q band at measured P
      volt_var_band_upper_measured_power
      active_power_given_volt_watt             min(measured P, Volt-Watt cap):
                                               what P should be given Volt-Watt
                                               (Volt-Watt only lowers P; no
                                               estimate, no circle)
      volt_var_band_lower_expected_power       accepted Q band at that P
      volt_var_band_upper_expected_power
      volt_watt_changed_volt_var_band          the two bands differ (only where
                                               measured P is above the cap)
      volt_watt_ceiling                        Volt-Watt conformance ceiling
                                               (curve at V - V tol, + P tol)
      volt_watt_exposed                        ceiling below the rating
    """
    # At least one dimension, so a single interval gives a one-row table.
    voltage = numpy.atleast_1d(_as_array(voltage))
    active_power = numpy.atleast_1d(_as_array(active_power))
    reactive_power = numpy.atleast_1d(_as_array(reactive_power))
    shape = numpy.broadcast(
        voltage, active_power, reactive_power, numpy.atleast_1d(_as_array(rating))
    ).shape
    voltage, active_power, reactive_power, rating = (
        numpy.broadcast_to(_as_array(values), shape).astype(float)
        for values in (voltage, active_power, reactive_power, rating)
    )
    if available_power_estimate is None:
        estimate = numpy.full(shape, numpy.nan)
    else:
        estimate = numpy.broadcast_to(
            _as_array(available_power_estimate), shape
        ).astype(float)

    voltage_for_requirement = requirement_voltage(
        voltage, active_power, reactive_power, rating, settings
    )

    # Limits (no tolerances).
    curve = volt_var_curve(voltage_for_requirement, rating)
    cap = volt_watt_cap(voltage_for_requirement, rating)
    circle_measured = circle_limit(reactive_power, rating)
    circle_required = circle_limit(curve, rating)
    if settings.circle_reactive_power == "required":
        circle_chosen = circle_required
    else:  # "measured" or "both" (headline follows measured)
        circle_chosen = circle_measured

    available_power, clipped_power = cap_available_power(estimate, rating)
    expected = numpy.minimum(available_power, numpy.minimum(circle_chosen, cap))
    expected_required = numpy.minimum(
        available_power, numpy.minimum(circle_required, cap)
    )
    measured_generation = numpy.clip(active_power, 0.0, None)
    expected_without_estimate = numpy.minimum(
        measured_generation, numpy.minimum(circle_chosen, cap)
    )

    # Conformance side (tolerances from settings, shared rules).
    reactive_tolerance = settings.reactive_power_tolerance
    active_tolerance = settings.active_power_tolerance
    voltage_tolerance = settings.voltage_tolerance
    zone = vvar_zone(
        voltage_for_requirement,
        active_power,
        rating,
        active_tolerance,
        reactive_tolerance,
        voltage_tolerance,
        settings.volt_var_zone_rule,
    )
    band_lower_measured, band_upper_measured = vvar_band(
        voltage_for_requirement,
        active_power,
        rating,
        reactive_tolerance,
        active_tolerance,
        voltage_tolerance,
    )
    # The band "given Volt-Watt" is read at measured P lowered to the
    # Volt-Watt cap: Volt-Watt can only lower P, so neither the estimate (which
    # can sit above measured P) nor the circle (a Volt-VAr limit) enters it.
    power_for_expected_band = numpy.minimum(measured_generation, cap)
    band_lower_expected, band_upper_expected = vvar_band(
        voltage_for_requirement,
        power_for_expected_band,
        rating,
        reactive_tolerance,
        active_tolerance,
        voltage_tolerance,
    )
    band_tie = _RELATIVE_TIE * rating
    band_changed = (numpy.abs(band_lower_measured - band_lower_expected) > band_tie) | (
        numpy.abs(band_upper_measured - band_upper_expected) > band_tie
    )
    ceiling = vw_ceiling(
        voltage_for_requirement, rating, active_tolerance, voltage_tolerance
    )
    exposed = vw_exposed(
        voltage_for_requirement,
        rating,
        active_tolerance,
        voltage_tolerance,
        rule="band",
    )

    frame = pandas.DataFrame(
        {
            "requirement_voltage": voltage_for_requirement,
            "volt_var_curve": curve,
            "volt_watt_cap": cap,
            "circle_limit_measured_reactive_power": circle_measured,
            "circle_limit_required_reactive_power": circle_required,
            "circle_limit": circle_chosen,
            "available_power_estimate": estimate,
            "available_power": available_power,
            "clipped_power": clipped_power,
            "expected_active_power": expected,
            "expected_active_power_required_reactive_power": expected_required,
            "expected_active_power_without_estimate": expected_without_estimate,
            "active_power_given_volt_watt": power_for_expected_band,
            "binding_limit": binding_limit(available_power, circle_chosen, cap, rating),
            "binding_limit_required_reactive_power": binding_limit(
                available_power, circle_required, cap, rating
            ),
            "volt_var_zone": zone,
            "volt_var_band_lower_measured_power": band_lower_measured,
            "volt_var_band_upper_measured_power": band_upper_measured,
            "volt_var_band_lower_expected_power": band_lower_expected,
            "volt_var_band_upper_expected_power": band_upper_expected,
            "volt_watt_changed_volt_var_band": band_changed,
            "volt_watt_ceiling": ceiling,
            "volt_watt_exposed": exposed,
        }
    )
    # Missing measurements leave the conformance columns undefined.
    missing_measurement = (
        numpy.isnan(voltage) | numpy.isnan(active_power) | numpy.isnan(rating)
    )
    band_columns = [
        "volt_var_band_lower_measured_power",
        "volt_var_band_upper_measured_power",
        "volt_var_band_lower_expected_power",
        "volt_var_band_upper_expected_power",
    ]
    frame.loc[missing_measurement, band_columns] = numpy.nan
    frame.loc[missing_measurement, "volt_watt_changed_volt_var_band"] = False
    return frame


# ---------------------------------------------------------------------------
# 3. Small helpers used by the notebooks
# ---------------------------------------------------------------------------
def crossover_voltage(
    lower_voltage: float = 253.0, upper_voltage: float = 258.0
) -> float:
    """
    Voltage where the rating circle (with the curve Q) and the Volt-Watt cap
    are equal, with rating 1. Below it the circle is the tighter limit, above
    it the Volt-Watt cap (about 254.0 V for Australia A). Found by bisection.
    """

    def circle_minus_cap(voltage_value: float) -> float:
        curve_value = float(volt_var_curve(voltage_value, 1.0))
        return float(circle_limit(curve_value, 1.0)) - float(
            volt_watt_cap(voltage_value, 1.0)
        )

    low, high = lower_voltage, upper_voltage
    for _ in range(80):
        middle = 0.5 * (low + high)
        if circle_minus_cap(middle) < 0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)
