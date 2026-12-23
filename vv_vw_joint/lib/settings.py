"""
Settings for the joint Volt-VAr / Volt-Watt analysis.

One frozen settings object carries every choice, so a result can always be
traced back to the settings that produced it. Start from a preset and change
what you need:

    from vv_vw_joint.lib.settings import SOLAR_ANALYTICS
    settings = SOLAR_ANALYTICS.with_changes(rating_basis="s_99")

Tolerances (AS/NZS 4777.2:2020 Cl. 2.13, Table 2.5 "measurement and calculation
accuracy") are fractions:
  - reactive_power_tolerance and active_power_tolerance: of the rating;
  - voltage_tolerance: of the nominal voltage (230 V, so 0.01 = 2.3 V).

Presets (decided 16 Dec 2026):
  - SOLAR_ANALYTICS: independent monitoring devices. Q 4%, P 4%, V 1%.
  - OEM_INVERTER:    inverter telemetry. Q 4%, P 4%, no V tolerance (the
                     inverter responds to the same voltage we receive).
  - NO_TOLERANCE:    the literal standard; used for the Table G.2 checks.

Where each tolerance is used:
  - conformance (bands, Volt-Watt ceiling): all three;
  - curtailment (joint_requirement / attribution): none. The requirement at the
    measured voltage is the best estimate of the energy lost.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from shared.ciccada_config import CONFORMANCE

from vv_vw_joint.lib import _paths  # noqa: F401  (puts bms_sa_review on sys.path)

#: Which rating stands in for rated apparent power S.
#:   "ac_capacity_kw": recorded AC capacity (default; same basis as conformance).
#:   "s_99":           99th percentile of observed apparent power (sensitivity).
RATING_BASES = ("ac_capacity_kw", "s_99")

#: Which reactive power sets the room left for active power inside the rating.
#:   "measured": the Q the inverter actually delivered ("as operated", default).
#:   "required": the Q the Volt-VAr curve asks for at the measured voltage.
#:   "both":     report both; the headline columns follow "measured".
#: The "each mode alone" counterfactual always uses the required Q.
CIRCLE_REACTIVE_POWER_OPTIONS = ("measured", "required", "both")

#: Which export-limited sites to leave out of every analysis.
#:   "both":                 sites with flex_export_detected OR a positive export_limit_kw (default)
#:   "flex_export_detected": only sites flagged by the flat-P heuristic
#:   "export_limit_kw":      only sites with a user-entered export limit
#:   "none":                 keep every site
EXPORT_LIMIT_EXCLUSION_OPTIONS = (
    "both",
    "flex_export_detected",
    "export_limit_kw",
    "none",
)

#: Active power the Volt-VAr band (and zone) is judged at, for the headline results.
#:   "measured": the measured P (default; the agreed reading of Figure 2.1).
#:   "expected": what P should be given Volt-Watt (and the circle): with the
#:               estimate min(available, circle, cap); without it
#:               min(measured P, circle, cap). Both are always computed per
#:               interval; this picks which one the site results use.
VOLT_VAR_BAND_POWER_OPTIONS = ("measured", "expected")

#: Volt-VAr zone A rule (see shared.as4777_curves.vvar_zone).
VOLT_VAR_ZONE_RULES = ("band", "voltage")

#: Voltage at the inverter terminals, used for every test and limit (both
#: modes' conformance, the requirement and curtailment); the meter reads the
#: switchboard, lower while exporting (cable voltage rise).
#:   "none":                the measured voltage (default).
#:   "scaled_with_current": measured V + voltage_offset_at_full_output x (S / rating),
#:                          the AS/NZS 4777.1:2024 Cl. 3.3.3 form (rise grows with
#:                          the current; the design limit is 2% of 230 V = 4.6 V at
#:                          rated current).
#:   "constant":            measured V + voltage_offset_constant, every interval.
VOLTAGE_OFFSET_OPTIONS = ("none", "scaled_with_current", "constant")
_MAXIMUM_VOLTAGE_OFFSET = 15.0

_MAXIMUM_TOLERANCE = 0.2


@dataclass(frozen=True)
class JointSettings:
    """Every choice behind a joint Volt-VAr / Volt-Watt result."""

    data_source: str
    reactive_power_tolerance: float
    active_power_tolerance: float
    voltage_tolerance: float
    rating_basis: str = "ac_capacity_kw"
    circle_reactive_power: str = "measured"
    exclude_export_limited_sites: str = "both"
    # Voltage at the inverter terminals (VOLTAGE_OFFSET_OPTIONS). Off by default.
    voltage_offset: str = "none"
    voltage_offset_at_full_output: float = (
        4.6  # V at S = rating ("scaled_with_current")
    )
    voltage_offset_constant: float = 0.0  # V ("constant")
    volt_var_zone_rule: str = "band"
    volt_var_band_power: str = "measured"
    interval_minutes: int = 5

    @property
    def nominal_voltage(self) -> float:
        """Nominal voltage used for the voltage tolerance and voltage rise (230 V)."""
        return float(CONFORMANCE["V_NOMINAL"])

    @property
    def interval_hours(self) -> float:
        """Length of one interval in hours (power in kW x this = energy in kWh)."""
        return self.interval_minutes / 60.0

    def validate(self) -> "JointSettings":
        """Raise ValueError on any setting outside its allowed values; return self."""
        for name in (
            "reactive_power_tolerance",
            "active_power_tolerance",
            "voltage_tolerance",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= _MAXIMUM_TOLERANCE:
                raise ValueError(
                    f"{name} must be in [0, {_MAXIMUM_TOLERANCE}], got {value}"
                )
        checks = {
            "rating_basis": RATING_BASES,
            "circle_reactive_power": CIRCLE_REACTIVE_POWER_OPTIONS,
            "exclude_export_limited_sites": EXPORT_LIMIT_EXCLUSION_OPTIONS,
            "volt_var_zone_rule": VOLT_VAR_ZONE_RULES,
            "volt_var_band_power": VOLT_VAR_BAND_POWER_OPTIONS,
            "voltage_offset": VOLTAGE_OFFSET_OPTIONS,
        }
        for name, allowed in checks.items():
            if getattr(self, name) not in allowed:
                raise ValueError(
                    f"{name} must be one of {allowed}, got {getattr(self, name)!r}"
                )
        for name in ("voltage_offset_at_full_output", "voltage_offset_constant"):
            if (
                not -_MAXIMUM_VOLTAGE_OFFSET
                <= getattr(self, name)
                <= _MAXIMUM_VOLTAGE_OFFSET
            ):
                raise ValueError(
                    f"{name} must be within +-{_MAXIMUM_VOLTAGE_OFFSET} V, got {getattr(self, name)}"
                )
        if self.interval_minutes <= 0:
            raise ValueError("interval_minutes must be positive")
        return self

    def with_changes(self, **changes) -> "JointSettings":
        """A copy with some settings changed (validated)."""
        return replace(self, **changes).validate()

    def describe(self) -> dict:
        """All settings as a plain dict (for tables and notebook headers)."""
        return asdict(self)


SOLAR_ANALYTICS = JointSettings(
    data_source="solar_analytics",
    reactive_power_tolerance=0.04,
    active_power_tolerance=0.04,
    voltage_tolerance=0.01,
).validate()

OEM_INVERTER = JointSettings(
    data_source="oem_inverter",
    reactive_power_tolerance=0.04,
    active_power_tolerance=0.04,
    voltage_tolerance=0.0,
).validate()

NO_TOLERANCE = JointSettings(
    data_source="no_tolerance",
    reactive_power_tolerance=0.0,
    active_power_tolerance=0.0,
    voltage_tolerance=0.0,
).validate()

PRESETS = {
    "solar_analytics": SOLAR_ANALYTICS,
    "oem_inverter": OEM_INVERTER,
    "no_tolerance": NO_TOLERANCE,
}
