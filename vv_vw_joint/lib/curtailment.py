"""
Curtailment energy from the per-interval states (phase 3, notebook 04).
==============================================================================

Needs the available-power estimate (lib/estimate.py): intervals without it
have no curtailment and are counted in the coverage columns instead.

Per interval (attribution.attribute_curtailment, no tolerances, decided 16 Dec):
    A  available power: the estimate capped at the rating (clipping = the part
       above the rating, reported on its own, not curtailment)
    C  power circle limit (measured Q by default, settings.circle_reactive_power)
    W  Volt-Watt cap (curve at the measured voltage)
    E  = min(A, C, W), what P should be; joint loss = A - E
Methods:
    binding_limit (HEADLINE): the whole loss to the limit that sets P
    volt_var_alone / volt_watt_alone and their overlap (curve Q circle)
    volt_var_first, volt_watt_first, equal_sharing: sensitivities
Measured P against E:
    over_curtailment                 P below E (more curtailed than required);
                                     split into intervals flagged as a trip,
                                     off-after-trip or ramp (low P for another
                                     reason) and the rest
    should_have_curtailed_but_did_not  P above E, up to A
    measured_above_available         P above A (the estimate is too low)
Identity per interval: A - P = joint loss + over - should_have - above_available.

Only valid intervals (joint_state "valid") are used. Energies are kWh
(kW x interval hours). Fixed-voltage assumption: see attribution.py.
"""

from __future__ import annotations

import numpy
import pandas

from vv_vw_joint.lib.attribution import attribute_curtailment
from vv_vw_joint.lib.settings import JointSettings

#: Interval flags under which a low P has another cause than the two modes.
LOW_POWER_FLAGS = ("trip_suspect", "off_after_trip", "ramp_after_trip")

#: Loss columns per method, in report order: (label, Volt-VAr column, Volt-Watt column).
METHOD_COLUMNS = (
    (
        "binding limit (headline)",
        "binding_limit_volt_var_loss",
        "binding_limit_volt_watt_loss",
    ),
    ("each alone", "volt_var_alone_loss", "volt_watt_alone_loss"),
    (
        "Volt-VAr first",
        "volt_var_first_volt_var_loss",
        "volt_var_first_volt_watt_loss",
    ),
    (
        "Volt-Watt first",
        "volt_watt_first_volt_var_loss",
        "volt_watt_first_volt_watt_loss",
    ),
    (
        "equal sharing",
        "equal_sharing_volt_var_loss",
        "equal_sharing_volt_watt_loss",
    ),
)

#: Energy columns (kWh) the site tables carry.
ENERGY_COLUMNS = (
    "available_energy",
    "measured_energy",
    "clipped_energy",
    "joint_loss",
    "binding_limit_volt_var_loss",
    "binding_limit_volt_watt_loss",
    "volt_var_alone_loss",
    "volt_watt_alone_loss",
    "alone_overlap",
    "volt_var_first_volt_var_loss",
    "volt_var_first_volt_watt_loss",
    "volt_watt_first_volt_var_loss",
    "volt_watt_first_volt_watt_loss",
    "equal_sharing_volt_var_loss",
    "equal_sharing_volt_watt_loss",
    "over_curtailment",
    "over_curtailment_low_power_flagged",
    "should_have_curtailed_but_did_not",
    "measured_above_available",
)


def interval_curtailment(
    assessed: pandas.DataFrame, settings: JointSettings
) -> pandas.DataFrame:
    """
    Per-interval attribution (kW) for the valid intervals of an assessed
    frame. Intervals without an estimate keep NaN losses.
    """
    valid = assessed.loc[assessed["valid"]]
    split = attribute_curtailment(
        valid["available_power"].to_numpy(dtype=float),
        valid["circle_limit"].to_numpy(dtype=float),
        valid["volt_watt_cap"].to_numpy(dtype=float),
        measured_active_power=valid["active_power"].to_numpy(dtype=float),
        circle_for_alone=valid["circle_limit_required_reactive_power"].to_numpy(
            dtype=float
        ),
        rating=valid["rating"].to_numpy(dtype=float),
    )
    split.index = valid.index
    low_power = numpy.zeros(len(valid), dtype=bool)
    for flag in LOW_POWER_FLAGS:
        if flag in valid.columns:
            low_power |= valid[flag].fillna(False).to_numpy(dtype=bool)
    over = split["over_curtailment"].to_numpy()
    split["over_curtailment_low_power_flagged"] = numpy.where(low_power, over, 0.0)
    split["over_curtailment"] = numpy.where(low_power, 0.0, over)
    missing = numpy.isnan(over)
    split.loc[missing, "over_curtailment_low_power_flagged"] = numpy.nan
    split.loc[missing, "over_curtailment"] = numpy.nan
    split["clipped_power"] = valid["clipped_power"].to_numpy(dtype=float)
    split["has_estimate"] = ~numpy.isnan(split["available_power"].to_numpy())
    split["binding_limit"] = valid["binding_limit"].to_numpy()
    for column in ("site_id", "t_aest", "day", "month", "cohort", "rating"):
        split[column] = valid[column].to_numpy()
    return split


def _energy_by(
    split: pandas.DataFrame, by: list[str], settings: JointSettings
) -> pandas.DataFrame:
    """Sum kW x interval hours by group; coverage counts alongside."""
    hours = settings.interval_hours
    with_estimate = split.loc[split["has_estimate"]].copy()
    with_estimate["available_energy"] = with_estimate["available_power"]
    with_estimate["measured_energy"] = with_estimate["measured_active_power"]
    with_estimate["clipped_energy"] = with_estimate["clipped_power"]
    energy = (
        with_estimate.groupby(by)[list(ENERGY_COLUMNS)].sum(min_count=1) * hours
    ).reset_index()
    counts = split.groupby(by).agg(
        n_valid=("has_estimate", "size"),
        n_with_estimate=("has_estimate", "sum"),
        rating=("rating", "first"),
        cohort=("cohort", "first"),
    )
    binding = (
        with_estimate.loc[with_estimate["joint_loss"] > 0]
        .groupby(by)["binding_limit"]
        .value_counts()
        .unstack(fill_value=0)
        .add_prefix("n_curtailed_binding_")
    )
    table = counts.join(binding, how="left").reset_index()
    table = table.merge(energy, on=by, how="left")
    for column in table.columns:
        if column.startswith("n_curtailed_binding_"):
            table[column] = table[column].fillna(0).astype(int)
    table["estimate_coverage"] = table["n_with_estimate"] / table["n_valid"].where(
        table["n_valid"] > 0
    )
    return table


def site_curtailment(
    assessed: pandas.DataFrame, settings: JointSettings, by=("site_id", "month")
) -> pandas.DataFrame:
    """Curtailment energy (kWh) and estimate coverage per site and month."""
    return _energy_by(interval_curtailment(assessed, settings), list(by), settings)


def site_day_curtailment(
    assessed: pandas.DataFrame, settings: JointSettings
) -> pandas.DataFrame:
    """Curtailment energy (kWh) per site and day (for the explorer)."""
    table = _energy_by(
        interval_curtailment(assessed, settings), ["site_id", "day"], settings
    )
    keep = [
        "site_id",
        "day",
        "n_with_estimate",
        "available_energy",
        "joint_loss",
        "binding_limit_volt_var_loss",
        "binding_limit_volt_watt_loss",
        "clipped_energy",
        "over_curtailment",
        "should_have_curtailed_but_did_not",
    ]
    return table[keep].rename(columns={column: f"{column}_kwh" for column in keep[3:]})


# ---------------------------------------------------------------------------
# Fleet tables (from the site table; no interval data needed)
# ---------------------------------------------------------------------------
def method_table(site_table: pandas.DataFrame) -> pandas.DataFrame:
    """
    Fleet energy (MWh) per attribution method: Volt-VAr, Volt-Watt and their
    sum. Every method but "each alone" sums to the joint loss; for "each
    alone" the overlap row shows the part either mode would take.
    """
    joint = site_table["joint_loss"].sum() / 1000
    rows = []
    for label, volt_var_column, volt_watt_column in METHOD_COLUMNS:
        volt_var = site_table[volt_var_column].sum() / 1000
        volt_watt = site_table[volt_watt_column].sum() / 1000
        rows.append(
            {
                "method": label,
                "volt_var_mwh": volt_var,
                "volt_watt_mwh": volt_watt,
                "sum_mwh": volt_var + volt_watt,
                "joint_loss_mwh": joint,
            }
        )
    overlap = site_table["alone_overlap"].sum() / 1000
    rows.append(
        {
            "method": "each alone: overlap (either mode would take it)",
            "volt_var_mwh": numpy.nan,
            "volt_watt_mwh": numpy.nan,
            "sum_mwh": overlap,
            "joint_loss_mwh": joint,
        }
    )
    return pandas.DataFrame(rows)


def energy_balance(site_table: pandas.DataFrame) -> pandas.DataFrame:
    """
    Fleet energy (MWh) of every term, with each as a share of the available
    energy, and the estimate coverage. The identity
        available - measured = joint loss + over-curtailment (both columns)
                               - should have curtailed - measured above available
    is checked in the last row (its value should be about 0).
    """
    totals = {
        column: site_table[column].sum() / 1000
        for column in ENERGY_COLUMNS
        if column in site_table.columns
    }
    available = totals["available_energy"]
    labels = {
        "available_energy": "available: the estimate (estimate_source), capped at the rating",
        "measured_energy": "measured",
        "clipped_energy": "clipped (estimate above the rating; not curtailment)",
        "joint_loss": "joint loss (A - E): curtailment required by the two modes",
        "binding_limit_volt_var_loss": "  of which Volt-VAr (binding limit)",
        "binding_limit_volt_watt_loss": "  of which Volt-Watt (binding limit)",
        "over_curtailment": "over-curtailment (P below E), unflagged intervals; includes estimate error",
        "over_curtailment_low_power_flagged": "over-curtailment in trip / off / ramp intervals",
        "should_have_curtailed_but_did_not": "should have curtailed but did not (P above E)",
        "measured_above_available": "measured above available (estimate too low)",
    }
    rows = [
        {
            "term": label,
            "mwh": totals[column],
            "share_of_available": totals[column] / available
            if available
            else numpy.nan,
        }
        for column, label in labels.items()
    ]
    residual = (
        available
        - totals["measured_energy"]
        - totals["joint_loss"]
        - totals["over_curtailment"]
        - totals["over_curtailment_low_power_flagged"]
        + totals["should_have_curtailed_but_did_not"]
        + totals["measured_above_available"]
    )
    rows.append(
        {
            "term": "identity check (should be about 0)",
            "mwh": residual,
            "share_of_available": numpy.nan,
        }
    )
    table = pandas.DataFrame(rows)
    table.attrs["intervals_valid"] = int(site_table["n_valid"].sum())
    table.attrs["intervals_with_estimate"] = int(site_table["n_with_estimate"].sum())
    table.attrs["sites"] = int(site_table["site_id"].nunique())
    table.attrs["sites_with_estimate"] = int((site_table["n_with_estimate"] > 0).sum())
    return table


#: DC/AC ratio bands (panel size over inverter capacity).
DC_AC_BANDS = (0.0, 1.0, 1.1, 1.2, 1.3, numpy.inf)


def by_group(
    site_table: pandas.DataFrame,
    group: str = "cohort",
    metadata: pandas.DataFrame | None = None,
) -> pandas.DataFrame:
    """
    Fleet energy by group: "cohort" (1P / 3P) or "dc_ac_ratio" (needs the site
    metadata with dc_capacity_kw and ac_capacity_kw; bands DC_AC_BANDS).
    """
    table = site_table.copy()
    if group == "dc_ac_ratio":
        if metadata is None:
            raise ValueError("by_group(..., 'dc_ac_ratio') needs the site metadata")
        ratio = metadata.set_index("site_id")
        ratio = (ratio["dc_capacity_kw"] / ratio["ac_capacity_kw"]).rename(
            "dc_ac_ratio"
        )
        table = table.merge(ratio, left_on="site_id", right_index=True, how="left")
        table["dc_ac_ratio"] = pandas.cut(
            table["dc_ac_ratio"], DC_AC_BANDS, right=False
        ).astype(str)
    grouped = table.groupby(group, dropna=False)
    result = grouped.agg(
        sites=("site_id", "nunique"),
        sites_with_estimate=("n_with_estimate", lambda counts: int((counts > 0).sum())),
        available_mwh=("available_energy", "sum"),
        joint_loss_mwh=("joint_loss", "sum"),
        volt_var_binding_mwh=("binding_limit_volt_var_loss", "sum"),
        volt_watt_binding_mwh=("binding_limit_volt_watt_loss", "sum"),
        clipped_mwh=("clipped_energy", "sum"),
        over_curtailment_mwh=("over_curtailment", "sum"),
    )
    for column in result.columns:
        if column.endswith("_mwh"):
            result[column] = result[column] / 1000
    result["joint_loss_share_of_available"] = result["joint_loss_mwh"] / result[
        "available_mwh"
    ].where(result["available_mwh"] > 0)
    return result.reset_index()
