"""
Per-interval state of each mode, judged against the joint requirement.
==============================================================================

Input: the site-interval table from data.py (one row per site and interval,
sorted by site and time), plus optionally an available-power estimate column.

For every interval:

Volt-VAr (shared rules: bms_sa_review/shared, the same scoring as every
pipeline; tolerances from the settings):
  volt_var_zone       A response required / B sufficient power, no response
                      required / C low power, voltage exposed / D low power,
                      voltage deadband (shared.as4777_curves.ZONE_LABELS)
  volt_var_category   pass / adverse / inactive / significant_shortfall /
                      near_conformant / over_response / voltage_deadband_violation,
                      judged at the MEASURED active power (headline)
  volt_var_state      not_required  (zones B, C, D and inside the band)
                      conformant    (zone A and inside the band)
                      nonconformant (outside the band, any zone)
  volt_var_zone_at_expected_power, volt_var_category_at_expected_power,
  volt_var_state_at_expected_power
                      the same, with the zone and band read at the expected
                      active power: what P should be given Volt-Watt,
                      min(measured P, Volt-Watt cap).
                      settings.volt_var_band_power chooses which set the site
                      results use ("measured" by default).
  volt_var_conformant_if_volt_watt_had_acted
                      outside the band at measured P, inside it at expected P.
                      Not a Volt-VAr fault in itself: the Q is right for the P
                      the inverter should have had; the problem is that
                      Volt-Watt did not lower P (the xlsx counter-example,
                      258 V). The headline still judges Volt-VAr at measured P
                      (agreed reading), so these intervals stay non-conformant
                      there; this flag shows how many.

Volt-Watt (same rules as the two-metric glossary, 5 Dec 2026):
  volt_watt_state     not_exposed                   ceiling with tolerances >= rating
                      nonconformant_confirmed       P above the ceiling, estimate above it too
                      nonconformant_measured_only   P above the ceiling, estimate below it or missing
                      conformant                    estimate above the ceiling, P at or below it
                                                    (a response was required and given)
                      not_required                  exposed, estimate at or below the ceiling
                      unknown                       exposed, no estimate, P at or below the ceiling

Volt-Watt, Milestone #3 GHI table rule (comparison only; the Milestone #3
`Volt-Watt-ghi.ipynb`, the INSERT that builds `conformance_voltwattghi`):
  volt_watt_milestone3_limit   Volt-Watt curve (Table 3.6) at the measured voltage
                               + 4% of the rating (no voltage tolerance)
  volt_watt_milestone3_state   not_in_scope  measured V at or below 253 V
                               left_out      estimate present and at or below the limit
                               pass          V above 253 V, estimate above the limit or
                                             missing, P at or below the limit
                               failure       the same, P above the limit
  volt_watt_milestone3_cell    the same intervals in the cells of the required
                               response rate, on his limit: A1 / A2 / A3 output
                               above the limit with the estimate above it / at
                               or below it / missing; B1 / B2 / B3 output at or
                               below the limit, same order; not_in_scope.
                               Used for "required response rate, Milestone #3
                               tolerances" = (A1 + A2 + A3) / (A1 + A2 + A3 + B1).
  Uses the estimate as given (not capped at the rating), as Milestone #3 did. His
  rating is ac_capacity_kw: identical with the default rating basis.

Cross-mode:
  volt_watt_changed_volt_var_band  the accepted Q band at expected P differs from
                                   the band at measured P (from joint_requirement)

Operating flags (reported, never used to filter):
  trip_suspect            P falls below 1% of the rating from at least 20% in the
                          previous interval, right after high voltage: V above
                          265 V (Table 4.1) or the 10-minute mean (two intervals)
                          at or above 258 V (Table 4.3) minus an offset
  off_after_trip          the following intervals while P stays below 1%
  ramp_after_trip         the first intervals after output returns (Cl. 4.7 soft
                          ramp: 16.67%/min, about 1-2 five-minute intervals).
                          Low P here is not Volt-Watt.
  active_power_priority_suspect
                          zone A, apparent power at the rating (within the Q
                          tolerance), P above the circle with the curve Q (plus
                          the P tolerance) and Q short of the band: the inverter
                          seems to trim Q instead of P (hypothesis 2)

Not here yet: response times (Table 3.5), a per-interval export-limit
detector (export-limited sites are excluded in data.py instead).
"""

from __future__ import annotations

import numpy
import pandas
from shared.as4777_curves import vvar_category, vvar_zone
from shared.vvar_metrics import score_intervals

from vv_vw_joint.lib import _paths  # noqa: F401  (puts bms_sa_review on sys.path)
from vv_vw_joint.lib.joint_requirement import (
    joint_requirement,
    requirement_voltage,
    volt_watt_cap,
)
from vv_vw_joint.lib.settings import JointSettings

VOLT_VAR_STATES = ("not_required", "conformant", "nonconformant")
VOLT_WATT_STATES = (
    "not_exposed",
    "not_required",
    "unknown",
    "conformant",
    "nonconformant_confirmed",
    "nonconformant_measured_only",
)
#: Milestone #3 Volt-Watt rule (Milestone #3): intervals above this measured
#: voltage, limit = curve at the measured voltage + this share of the rating.
MILESTONE3_VOLT_WATT_START = 253.0
MILESTONE3_ACTIVE_POWER_TOLERANCE = 0.04
VOLT_WATT_MILESTONE3_STATES = ("not_in_scope", "left_out", "pass", "failure")

#: Volt-VAr categories where Q falls short of the band (used by the P-priority flag).
SHORTFALL_CATEGORIES = (
    "adverse",
    "inactive",
    "significant_shortfall",
    "near_conformant",
)

#: Flag parameters (fractions of the rating, volts, intervals).
TRIP_OUTPUT_FRACTION = 0.01
TRIP_PREVIOUS_OUTPUT_FRACTION = 0.20
OVERVOLTAGE_TRIP_VOLTAGE = 265.0  # Table 4.1, overvoltage 1
SUSTAINED_OVERVOLTAGE_VOLTAGE = 258.0  # Table 4.3, 10-minute average
RAMP_INTERVALS_AFTER_TRIP = 2
INTERVAL_TOLERANCE = pandas.Timedelta(minutes=5)


def assess_intervals(
    intervals: pandas.DataFrame,
    settings: JointSettings,
    available_power_estimate_column: str | None = None,
    sustained_overvoltage_offset: float = 0.0,
) -> pandas.DataFrame:
    """
    States and flags for every interval of a site-interval table (data.py).

    available_power_estimate_column: column holding the available-power
        estimate in kW (NaN where missing); None before the estimate pull.
    sustained_overvoltage_offset: volts subtracted from 258 V for the trip
        flag, to allow for the switchboard reading below the terminals.

    Returns the input columns plus the requirement, the states and the flags
    (one row per input row, same order). All powers in kW.
    """
    frame = intervals.reset_index(drop=True)
    complete = frame["all_circuits_present"].to_numpy(dtype=bool)
    # An interval with a missing PV circuit is invalid: scored as missing voltage.
    measured_voltage = numpy.where(
        complete, frame["voltage"].to_numpy(dtype=float), numpy.nan
    )
    active_power = frame["active_power"].to_numpy(dtype=float)
    reactive_power = frame["reactive_power"].to_numpy(dtype=float)
    rating = frame["rating"].to_numpy(dtype=float)
    # Every test and limit below uses this voltage: the measured voltage, or
    # the estimated voltage at the inverter terminals (settings.voltage_offset).
    voltage = requirement_voltage(
        measured_voltage, active_power, reactive_power, rating, settings
    )
    settings_offset_applied = settings.with_changes(voltage_offset="none")
    estimate = (
        frame[available_power_estimate_column].to_numpy(dtype=float)
        if available_power_estimate_column
        else None
    )

    # 1. Volt-VAr with the shared scoring (zone, category, validity).
    scoring_input = pandas.DataFrame(
        {
            "V": voltage,
            "P_kW": active_power,
            "Q_kvar": reactive_power,
            "s_rated": rating,
        }
    )
    scored = score_intervals(
        scoring_input,
        tol=settings.reactive_power_tolerance,
        p_tol=settings.active_power_tolerance,
        apply_p_tol_vvar=True,
        v_tol=settings.voltage_tolerance,
        zone_rule=settings.volt_var_zone_rule,
        with_legacy=False,
        with_milestone3=False,
    )
    valid = scored["valid"].to_numpy(dtype=bool)

    # 2. Joint requirement (limits, expected P, bands, Volt-Watt ceiling).
    requirement = joint_requirement(
        voltage, active_power, reactive_power, rating, settings_offset_applied, estimate
    )

    # 3. Volt-VAr states.
    zone = scored["zone"].to_numpy(dtype=object)
    category = scored["category"].to_numpy(dtype=object)
    volt_var_state = numpy.full(len(frame), None, dtype=object)
    inside = category == "pass"
    volt_var_state[valid & inside & (zone == "A")] = "conformant"
    volt_var_state[valid & inside & (zone != "A")] = "not_required"
    volt_var_state[valid & ~inside] = "nonconformant"

    # Zone and band at what P should be given Volt-Watt: min(measured P, cap).
    power_for_expected_band = requirement["active_power_given_volt_watt"].to_numpy()
    category_at_expected = numpy.full(len(frame), None, dtype=object)
    zone_at_expected = numpy.full(len(frame), None, dtype=object)
    if valid.any():
        zone_at_expected[valid] = vvar_zone(
            voltage[valid],
            power_for_expected_band[valid],
            rating[valid],
            settings.active_power_tolerance,
            settings.reactive_power_tolerance,
            settings.voltage_tolerance,
            settings.volt_var_zone_rule,
        )
        category_at_expected[valid] = vvar_category(
            reactive_power[valid],
            voltage[valid],
            power_for_expected_band[valid],
            rating[valid],
            settings.reactive_power_tolerance,
            settings.active_power_tolerance,
            settings.voltage_tolerance,
        )
    conformant_if_volt_watt_had_acted = (
        valid & ~inside & (category_at_expected == "pass")
    )
    inside_at_expected = category_at_expected == "pass"
    state_at_expected = numpy.full(len(frame), None, dtype=object)
    state_at_expected[valid & inside_at_expected & (zone_at_expected == "A")] = (
        "conformant"
    )
    state_at_expected[valid & inside_at_expected & (zone_at_expected != "A")] = (
        "not_required"
    )
    state_at_expected[valid & ~inside_at_expected] = "nonconformant"

    # 4. Volt-Watt states.
    ceiling = requirement["volt_watt_ceiling"].to_numpy()
    exposed = requirement["volt_watt_exposed"].to_numpy(dtype=bool) & valid
    available = requirement["available_power"].to_numpy()
    tie = 1e-9 * rating
    with numpy.errstate(invalid="ignore"):
        above_ceiling = active_power > ceiling + tie
        estimate_missing = numpy.isnan(available)
        estimate_above = ~estimate_missing & (available > ceiling + tie)
    volt_watt_state = numpy.full(len(frame), None, dtype=object)
    volt_watt_state[valid & ~exposed] = "not_exposed"
    volt_watt_state[exposed & above_ceiling & estimate_above] = (
        "nonconformant_confirmed"
    )
    volt_watt_state[exposed & above_ceiling & ~estimate_above] = (
        "nonconformant_measured_only"
    )
    volt_watt_state[exposed & ~above_ceiling & estimate_above] = "conformant"
    volt_watt_state[exposed & ~above_ceiling & ~estimate_missing & ~estimate_above] = (
        "not_required"
    )
    volt_watt_state[exposed & ~above_ceiling & estimate_missing] = "unknown"

    # 4b. Milestone #3 Volt-Watt, GHI table rule (comparison only).
    milestone3_limit = (
        volt_watt_cap(voltage, rating) + MILESTONE3_ACTIVE_POWER_TOLERANCE * rating
    )
    raw_estimate = numpy.full(len(frame), numpy.nan) if estimate is None else estimate
    with numpy.errstate(invalid="ignore"):
        in_scope = valid & (voltage > MILESTONE3_VOLT_WATT_START)
        counted = in_scope & (
            numpy.isnan(raw_estimate) | (raw_estimate > milestone3_limit)
        )
        above_limit = active_power > milestone3_limit
    milestone3_state = numpy.full(len(frame), None, dtype=object)
    milestone3_state[valid & ~in_scope] = "not_in_scope"
    milestone3_state[in_scope & ~counted] = "left_out"
    milestone3_state[counted & ~above_limit] = "pass"
    milestone3_state[counted & above_limit] = "failure"
    with numpy.errstate(invalid="ignore"):
        estimate_missing_raw = numpy.isnan(raw_estimate)
        estimate_above_limit = ~estimate_missing_raw & (raw_estimate > milestone3_limit)
    milestone3_cell = numpy.full(len(frame), None, dtype=object)
    milestone3_cell[valid & ~in_scope] = "not_in_scope"
    for name, row_mask, column_mask in (
        ("A1", above_limit, estimate_above_limit),
        ("A2", above_limit, ~estimate_missing_raw & ~estimate_above_limit),
        ("A3", above_limit, estimate_missing_raw),
        ("B1", ~above_limit, estimate_above_limit),
        ("B2", ~above_limit, ~estimate_missing_raw & ~estimate_above_limit),
        ("B3", ~above_limit, estimate_missing_raw),
    ):
        milestone3_cell[in_scope & row_mask & column_mask] = name

    # 5. Flags.
    trip, off, ramp = _trip_flags(
        frame, measured_voltage, active_power, rating, sustained_overvoltage_offset
    )
    apparent_power = numpy.hypot(active_power, reactive_power)
    with numpy.errstate(invalid="ignore"):
        priority_suspect = (
            valid
            & (zone == "A")
            & numpy.isin(category, SHORTFALL_CATEGORIES)
            & (apparent_power >= (1.0 - settings.reactive_power_tolerance) * rating)
            & (
                active_power
                > requirement["circle_limit_required_reactive_power"].to_numpy()
                + settings.active_power_tolerance * rating
            )
        )

    assessed = frame.copy()
    assessed["valid"] = valid
    assessed["assessment_voltage"] = voltage  # = voltage unless voltage_offset is set
    assessed["volt_var_zone"] = zone
    assessed["volt_var_category"] = category
    assessed["volt_var_state"] = volt_var_state
    assessed["volt_var_zone_at_expected_power"] = zone_at_expected
    assessed["volt_var_category_at_expected_power"] = category_at_expected
    assessed["volt_var_state_at_expected_power"] = state_at_expected
    assessed["volt_var_conformant_if_volt_watt_had_acted"] = (
        conformant_if_volt_watt_had_acted
    )
    for column in (
        "volt_var_curve",
        "volt_var_band_lower_measured_power",
        "volt_var_band_upper_measured_power",
        "volt_var_band_lower_expected_power",
        "volt_var_band_upper_expected_power",
        "volt_watt_changed_volt_var_band",
        "volt_watt_cap",
        "volt_watt_ceiling",
        "volt_watt_exposed",
        "circle_limit",
        "circle_limit_required_reactive_power",
        "available_power_estimate",
        "available_power",
        "clipped_power",
        "expected_active_power",
        "expected_active_power_without_estimate",
        "binding_limit",
    ):
        assessed[column] = requirement[column].to_numpy()
    assessed["volt_watt_changed_volt_var_band"] = (
        assessed["volt_watt_changed_volt_var_band"] & valid
    )
    assessed["volt_watt_state"] = volt_watt_state
    assessed["volt_watt_milestone3_limit"] = milestone3_limit
    assessed["volt_watt_milestone3_state"] = milestone3_state
    assessed["volt_watt_milestone3_cell"] = milestone3_cell
    assessed["trip_suspect"] = trip
    assessed["off_after_trip"] = off
    assessed["ramp_after_trip"] = ramp
    assessed["active_power_priority_suspect"] = priority_suspect
    for column, value in settings.describe().items():
        if column in (
            "reactive_power_tolerance",
            "active_power_tolerance",
            "voltage_tolerance",
            "rating_basis",
            "circle_reactive_power",
            "volt_var_band_power",
            "voltage_offset",
            "voltage_offset_at_full_output",
            "voltage_offset_constant",
        ):
            assessed[column] = value
    return assessed


def _trip_flags(frame, voltage, active_power, rating, sustained_overvoltage_offset):
    """
    Trip, off-after-trip and ramp-after-trip flags. The frame must be sorted by
    site and time; "previous" means the interval 5 minutes earlier at the same
    site (a gap breaks the chain).
    """
    count = len(frame)
    trip = numpy.zeros(count, dtype=bool)
    off = numpy.zeros(count, dtype=bool)
    ramp = numpy.zeros(count, dtype=bool)
    if count < 3:
        return trip, off, ramp

    site = frame["site_id"].to_numpy()
    time = pandas.to_datetime(frame["t_aest"]).to_numpy()
    step = numpy.timedelta64(int(INTERVAL_TOLERANCE.total_seconds()), "s")

    def follows(offset):
        """True where row i-offset is the same site exactly offset x 5 minutes earlier."""
        result = numpy.zeros(count, dtype=bool)
        result[offset:] = (site[offset:] == site[:-offset]) & (
            time[offset:] - time[:-offset] == offset * step
        )
        return result

    previous_power = numpy.full(count, numpy.nan)
    previous_power[1:] = active_power[:-1]
    previous_voltage = numpy.full(count, numpy.nan)
    previous_voltage[1:] = voltage[:-1]
    second_previous_voltage = numpy.full(count, numpy.nan)
    second_previous_voltage[2:] = voltage[:-2]
    one_back, two_back = follows(1), follows(2)
    with numpy.errstate(invalid="ignore"):
        low_now = active_power < TRIP_OUTPUT_FRACTION * rating
        high_before = previous_power >= TRIP_PREVIOUS_OUTPUT_FRACTION * rating
        overvoltage = previous_voltage > OVERVOLTAGE_TRIP_VOLTAGE
        ten_minute_mean = 0.5 * (previous_voltage + second_previous_voltage)
        sustained = two_back & (
            ten_minute_mean
            >= SUSTAINED_OVERVOLTAGE_VOLTAGE - sustained_overvoltage_offset
        )
    trip = one_back & low_now & high_before & (overvoltage | sustained)

    # Walk forward from each trip (trips are rare, so a loop is fine).
    for start in numpy.flatnonzero(trip):
        index = start
        off[index] = True
        while (
            index + 1 < count
            and site[index + 1] == site[index]
            and (time[index + 1] - time[index] == step)
            and active_power[index + 1] < TRIP_OUTPUT_FRACTION * rating[index + 1]
        ):
            index += 1
            off[index] = True
        for _ in range(RAMP_INTERVALS_AFTER_TRIP):
            if (
                index + 1 < count
                and site[index + 1] == site[index]
                and time[index + 1] - time[index] == step
            ):
                index += 1
                ramp[index] = True
            else:
                break
    off &= ~trip  # the trip interval itself is flagged as trip_suspect
    return trip, off, ramp
