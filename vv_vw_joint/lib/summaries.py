"""
Site-level results from the per-interval states (joint_state.assess_intervals).
==============================================================================

Volt-VAr: the shared metrics (bms_sa_review/shared/vvar_metrics: zone_counts
and conformance_metrics), unchanged:
    required response rate (DEFAULT metric, decided 17 Dec 2026), reported as
        before: the share of required-response intervals that fail
        (required_response_nonconformance_rate); conformant if <= 10%;
    conformance_frequency = 1 - non-conformance frequency (second metric),
        conformant if >= 90% (the same boundary as non-conformance <= 10%).

Volt-Watt (two-metric glossary, 5 Dec 2026):
    non-conformance frequency = P above the ceiling / every valid interval,
        reported as conformance frequency = 1 - that (>= 90%: conformant);
        not assessable below 288 valid intervals.
    required response rate (a FAILURE share, as for Volt-VAr):
        failures (confirmed + measured-only) /
        (intervals with the estimate above the ceiling + measured-only failures);
        not assessable below 10 intervals with the estimate above the ceiling.
        Needs the estimate, so it is "not assessable" before phase 3.

Volt-Watt, Milestone #3 GHI table rule (COMPARISON ONLY, the Milestone #3
conformance_voltwattghi): failures / (intervals above 253 V with the estimate
above the limit or missing), limit = curve at the measured voltage + 4%;
conformant if <= 10%; no minimum (as Milestone #3). volt_watt_interval_cells puts
it next to the headline with the interval cells A1-B3.

Site-day groups for the explorer (notebook 03):
    volt_var_only   the day has zone A intervals and no Volt-Watt exposed interval
    both_exposed    the day has Volt-Watt exposed intervals (above the tolerant
                    Volt-Watt start, which is always inside Volt-VAr's range)
    neither         neither
"""

from __future__ import annotations

import numpy
import pandas
from shared.ciccada_config import CONFORMANCE
from shared.vvar_metrics import (
    conformance_metrics,
    expected_intervals,
    sum_counts,
    zone_counts,
)

from vv_vw_joint.lib import _paths  # noqa: F401  (puts bms_sa_review on sys.path)
from vv_vw_joint.lib.joint_state import VOLT_WATT_STATES

DEFAULT_METRIC = "required_response_rate"
SITE_THRESHOLD = 0.10  # share of failures (10% rule) = conformance of at least 90%
VOLT_WATT_MINIMUM_RESPONSE_REQUIRED = CONFORMANCE["VW_MIN_RESPONSE_REQUIRED_INTERVALS"]
FREQUENCY_MINIMUM_VALID_INTERVALS = CONFORMANCE["FREQUENCY_MIN_VALID_INTERVALS"]

#: Volt-Watt states counted per day in the site-day table.
VOLT_WATT_DAY_STATES = (
    "conformant",
    "nonconformant_confirmed",
    "nonconformant_measured_only",
    "not_required",
    "unknown",
)

FLAG_COLUMNS = (
    "volt_watt_changed_volt_var_band",
    "volt_var_conformant_if_volt_watt_had_acted",
    "trip_suspect",
    "off_after_trip",
    "ramp_after_trip",
    "active_power_priority_suspect",
)


def band_power(assessed: pandas.DataFrame, choice: str | None = None) -> str:
    """
    Which active power the Volt-VAr results use: the explicit choice, else the
    settings recorded on the assessed table (settings.volt_var_band_power),
    else "measured".
    """
    if choice is not None:
        return choice
    if "volt_var_band_power" in assessed.columns and len(assessed):
        return str(assessed["volt_var_band_power"].iloc[0])
    return "measured"


def volt_var_columns(choice: str) -> dict:
    """Zone, category and state columns for "measured" or "expected" active power."""
    if choice == "measured":
        return {
            "zone": "volt_var_zone",
            "category": "volt_var_category",
            "state": "volt_var_state",
        }
    if choice == "expected":
        return {
            "zone": "volt_var_zone_at_expected_power",
            "category": "volt_var_category_at_expected_power",
            "state": "volt_var_state_at_expected_power",
        }
    raise ValueError(f"band power must be 'measured' or 'expected', got {choice!r}")


def _verdict(failure_share, assessable):
    verdict = numpy.where(
        failure_share <= SITE_THRESHOLD, "conformant", "non-conformant"
    )
    return numpy.where(assessable, verdict, "not assessable")


def volt_var_site_results(
    assessed: pandas.DataFrame,
    by=("site_id", "month"),
    failure_definition=None,
    volt_var_band_power: str | None = None,
) -> pandas.DataFrame:
    """
    Volt-VAr counts and metrics per group (shared zone_counts + conformance_metrics),
    plus conformance_frequency and its verdict.
    volt_var_band_power: "measured" (default) or "expected" (zone and band read at
    what P should be given Volt-Watt); None = the settings recorded on `assessed`.
    """
    choice = band_power(assessed, volt_var_band_power)
    columns = volt_var_columns(choice)
    scored = assessed.drop(
        columns=[c for c in ("zone", "category") if c in assessed.columns]
    ).rename(columns={columns["zone"]: "zone", columns["category"]: "category"})
    scored = scored.assign(
        missing_v=scored["voltage"].isna() | ~scored["all_circuits_present"],
        v_out_of_range=False,
        missing_p=scored["active_power"].isna(),
        missing_q=scored["reactive_power"].isna(),
        missing_rating=scored["rating"].isna() | ~(scored["rating"] > 0),
    )
    counts = zone_counts(scored, by=list(by), day_col="day")
    if "month" in by:
        counts["n_expected"] = [
            expected_intervals(*map(int, month.split("-"))) for month in counts["month"]
        ]
    results = conformance_metrics(
        counts,
        failure_definition=failure_definition
        or CONFORMANCE["FAILURE_DEFINITION_DEFAULT"],
    )
    results["conformance_frequency"] = 1.0 - results["nonconformance_frequency"]
    results["conformance_frequency_verdict"] = results[
        "nonconformance_frequency_verdict"
    ]
    results["volt_var_band_power"] = choice
    return results


#: Volt-Watt state counts kept per site (the derived counts are recomputed).
VOLT_WATT_STATE_COUNTS = tuple(f"n_volt_watt_{state}" for state in VOLT_WATT_STATES)
MILESTONE3_STATE_COUNTS = tuple(
    f"n_volt_watt_milestone3_{state}"
    for state in ("not_in_scope", "left_out", "pass", "failure")
)


def volt_watt_site_results(
    assessed: pandas.DataFrame, by=("site_id", "month")
) -> pandas.DataFrame:
    """Volt-Watt counts per group, then the metrics (volt_watt_metrics)."""
    by = list(by)
    valid = assessed.loc[assessed["valid"]]
    counts = valid.groupby(by)["volt_watt_state"].value_counts().unstack(fill_value=0)
    for state in VOLT_WATT_STATES:
        if state not in counts.columns:
            counts[state] = 0
    counts = counts[list(VOLT_WATT_STATES)].add_prefix("n_volt_watt_")
    counts["n_valid"] = valid.groupby(by).size()
    counts = counts.reset_index()
    if "volt_watt_milestone3_state" in valid.columns:
        milestone3 = (
            valid.groupby(by)["volt_watt_milestone3_state"]
            .value_counts()
            .unstack(fill_value=0)
        )
        for state in ("not_in_scope", "left_out", "pass", "failure"):
            if state not in milestone3.columns:
                milestone3[state] = 0
        milestone3 = milestone3[["not_in_scope", "left_out", "pass", "failure"]]
        milestone3 = milestone3.add_prefix("n_volt_watt_milestone3_").reset_index()
        counts = counts.merge(milestone3, on=by, how="left")
    if "volt_watt_milestone3_cell" in valid.columns:
        cells = (
            valid.groupby(by)["volt_watt_milestone3_cell"]
            .value_counts()
            .unstack(fill_value=0)
        )
        for cell in MILESTONE3_CELLS:
            if cell not in cells.columns:
                cells[cell] = 0
        cells = cells[list(MILESTONE3_CELLS)].add_prefix("n_volt_watt_milestone3_cell_")
        counts = counts.merge(cells.reset_index(), on=by, how="left")
    return volt_watt_metrics(counts)


def volt_watt_metrics(counts: pandas.DataFrame) -> pandas.DataFrame:
    """
    The Volt-Watt metrics from the state counts (any grouping: site-month,
    site over several months). Needs n_valid and the n_volt_watt_* state
    counts; the Milestone #3 metrics are added when their counts are present.
    """
    counts = counts.copy()
    failures = (
        counts["n_volt_watt_nonconformant_confirmed"]
        + counts["n_volt_watt_nonconformant_measured_only"]
    )
    counts["n_volt_watt_exposed"] = (
        counts["n_valid"] - counts["n_volt_watt_not_exposed"]
    )
    counts["n_volt_watt_response_required"] = (
        counts["n_volt_watt_conformant"] + counts["n_volt_watt_nonconformant_confirmed"]
    )
    frequency_assessable = counts["n_valid"] >= FREQUENCY_MINIMUM_VALID_INTERVALS
    nonconformance_frequency = failures / counts["n_valid"].where(counts["n_valid"] > 0)
    counts["volt_watt_nonconformance_frequency"] = nonconformance_frequency
    counts["volt_watt_conformance_frequency"] = 1.0 - nonconformance_frequency
    counts["volt_watt_conformance_frequency_verdict"] = _verdict(
        nonconformance_frequency, frequency_assessable
    )

    denominator = (
        counts["n_volt_watt_response_required"]
        + counts["n_volt_watt_nonconformant_measured_only"]
    )
    required_assessable = (
        counts["n_volt_watt_response_required"] >= VOLT_WATT_MINIMUM_RESPONSE_REQUIRED
    )
    rate = failures / denominator.where(denominator > 0)
    counts["volt_watt_required_response_rate"] = rate.where(required_assessable)
    counts["volt_watt_required_response_rate_verdict"] = _verdict(
        rate.fillna(1.0), required_assessable
    )

    # Milestone #3 GHI table rule (comparison only; no minimum, as Milestone #3).
    if "n_volt_watt_milestone3_failure" in counts.columns:
        counted = (
            counts["n_volt_watt_milestone3_pass"]
            + counts["n_volt_watt_milestone3_failure"]
        )
        share = counts["n_volt_watt_milestone3_failure"] / counted.where(counted > 0)
        counts["volt_watt_milestone3_failure_share"] = share
        counts["volt_watt_milestone3_verdict"] = _verdict(
            share.fillna(1.0), counted > 0
        )

    # Required response rate, Milestone #3 tolerances: our counting rule on
    # the Milestone #3 limit (curve at the measured voltage + 4%, from 253 V).
    prefix = "n_volt_watt_milestone3_cell_"
    if f"{prefix}A1" in counts.columns:
        failures_m3 = (
            counts[f"{prefix}A1"] + counts[f"{prefix}A2"] + counts[f"{prefix}A3"]
        )
        required_m3 = counts[f"{prefix}A1"] + counts[f"{prefix}B1"]
        denominator_m3 = failures_m3 + counts[f"{prefix}B1"]
        assessable_m3 = required_m3 >= VOLT_WATT_MINIMUM_RESPONSE_REQUIRED
        rate_m3 = failures_m3 / denominator_m3.where(denominator_m3 > 0)
        counts["volt_watt_required_response_rate_milestone3_tolerances"] = (
            rate_m3.where(assessable_m3)
        )
        counts["volt_watt_required_response_rate_milestone3_tolerances_verdict"] = (
            _verdict(rate_m3.fillna(1.0), assessable_m3)
        )
    return counts


def flag_counts(
    assessed: pandas.DataFrame, by=("site_id", "month")
) -> pandas.DataFrame:
    """Number of intervals with each flag, per group (valid intervals only)."""
    valid = assessed.loc[assessed["valid"]]
    counts = valid.groupby(list(by))[list(FLAG_COLUMNS)].sum().add_prefix("n_")
    return counts.reset_index()


#: Volt-VAr columns kept in the site table (renamed volt_var_<column>).
VOLT_VAR_KEEP = (
    "n_A",
    "n_days_A",
    "voltage_exposure",
    "conformance_frequency",
    "conformance_frequency_verdict",
    "nonconformance_frequency",
    "nonconformance_frequency_verdict",
    "required_response_nonconformance_rate",
    "required_response_rate_verdict",
)
#: Prefix of the Volt-VAr zone counts kept in the site table, so months can be
#: added up (pool_site_results) and the shared metrics recomputed.
VOLT_VAR_COUNT_PREFIX = "volt_var_count_"
_VOLT_VAR_COUNT_EXTRA = ("tol", "p_tol_vvar", "v_tol")


def _volt_var_table(results: pandas.DataFrame, by: list) -> pandas.DataFrame:
    """Site-table Volt-VAr columns from conformance_metrics output, plus its counts."""
    table = results[by + ["n_valid"]].copy()
    for column in VOLT_VAR_KEEP:
        if column in results.columns:
            table[f"volt_var_{column}"] = results[column].to_numpy()
    table["volt_var_band_power"] = results["volt_var_band_power"].to_numpy()
    count_columns = [c for c in results.columns if c.startswith("n_")] + [
        c for c in _VOLT_VAR_COUNT_EXTRA if c in results.columns
    ]
    for column in count_columns:
        table[f"{VOLT_VAR_COUNT_PREFIX}{column}"] = results[column].to_numpy()
    return table


def site_results(
    assessed: pandas.DataFrame,
    by=("site_id", "month"),
    volt_var_band_power: str | None = None,
) -> pandas.DataFrame:
    """Volt-VAr, Volt-Watt and flag results side by side, one row per group."""
    by = list(by)
    volt_var = _volt_var_table(
        volt_var_site_results(assessed, by, volt_var_band_power=volt_var_band_power),
        by,
    )
    volt_watt = volt_watt_site_results(assessed, by).drop(columns=["n_valid"])
    flags = flag_counts(assessed, by)
    cohort = assessed.groupby(by)["cohort"].first().reset_index()
    return (
        volt_var.merge(volt_watt, on=by, how="left")
        .merge(flags, on=by, how="left")
        .merge(cohort, on=by, how="left")
    )


def pool_site_results(
    site_table: pandas.DataFrame, by=("site_id",)
) -> pandas.DataFrame:
    """
    One row per site over several months, as Milestone #3 combined periods
    (V-Var-Conf-impact.ipynb: per site, the sum of failures over the sum of
    the counted intervals, then the 10% rule once). Every count is added up
    and every metric recomputed from the totals with the same rules and
    minimums (none for Milestone #3). Needs site tables from runs that kept
    the Volt-VAr counts (after 18 Dec 2026).
    """
    by = list(by)
    count_columns = [
        c for c in site_table.columns if c.startswith(VOLT_VAR_COUNT_PREFIX)
    ]
    if not count_columns:
        raise ValueError(
            "These site tables have no Volt-VAr counts to add up: re-run the "
            "month(s) with the current code (notebook 04 or 02, RUN = True)."
        )
    # Volt-VAr: the shared counts, added up, then the shared metrics.
    volt_var_counts = site_table[by + count_columns].rename(
        columns=lambda c: c.removeprefix(VOLT_VAR_COUNT_PREFIX)
    )
    summed = sum_counts(volt_var_counts, by=by)
    results = conformance_metrics(summed)
    results["conformance_frequency"] = 1.0 - results["nonconformance_frequency"]
    results["conformance_frequency_verdict"] = results[
        "nonconformance_frequency_verdict"
    ]
    results["volt_var_band_power"] = site_table["volt_var_band_power"].iloc[0]
    volt_var = _volt_var_table(results, by)
    # Volt-Watt: the state counts added up, then the same metrics.
    volt_watt_columns = [
        c
        for c in site_table.columns
        if c in VOLT_WATT_STATE_COUNTS
        or c in MILESTONE3_STATE_COUNTS
        or c.startswith("n_volt_watt_milestone3_cell_")
    ]
    volt_watt = site_table.groupby(by)[volt_watt_columns].sum().reset_index()
    volt_watt = volt_watt.merge(volt_var[by + ["n_valid"]], on=by, how="left")
    volt_watt = volt_watt_metrics(volt_watt).drop(columns=["n_valid"])
    # Flags and descriptors.
    flags = site_table.groupby(by)[[f"n_{flag}" for flag in FLAG_COLUMNS]].sum()
    descriptors = site_table.groupby(by).agg(
        cohort=("cohort", "first"),
        n_months=("month", "nunique") if "month" in site_table else ("cohort", "size"),
        first_month=("month", "min") if "month" in site_table else ("cohort", "first"),
        last_month=("month", "max") if "month" in site_table else ("cohort", "first"),
    )
    return (
        volt_var.merge(volt_watt, on=by, how="left")
        .merge(flags.reset_index(), on=by, how="left")
        .merge(descriptors.reset_index(), on=by, how="left")
    )


def site_day_table(
    assessed: pandas.DataFrame, volt_var_band_power: str | None = None
) -> pandas.DataFrame:
    """
    One row per site and day, for choosing examples in notebook 03:
    exposure group, interval counts, each mode's day outcome and the flags.

    Day outcomes (for picking examples only, not a metric):
      Volt-VAr:  share of zone A intervals outside the band (any category) <= 10% -> conformant
      Volt-Watt: share of exposed intervals above the ceiling <= 10% -> conformant
    """
    columns = volt_var_columns(band_power(assessed, volt_var_band_power))
    valid = assessed.loc[assessed["valid"]].copy()
    valid["zone_a"] = valid[columns["zone"]] == "A"
    valid["zone_a_failure"] = valid["zone_a"] & (
        valid[columns["state"]] == "nonconformant"
    )
    valid["volt_watt_exposed_interval"] = valid["volt_watt_state"] != "not_exposed"
    valid["volt_watt_failure"] = valid["volt_watt_state"].isin(
        ["nonconformant_confirmed", "nonconformant_measured_only"]
    )
    valid["zone_a_conformant"] = valid["zone_a"] & (
        valid[columns["state"]] == "conformant"
    )
    for state in VOLT_WATT_DAY_STATES:
        valid[f"volt_watt_{state}"] = valid["volt_watt_state"] == state
    grouped = valid.groupby(["site_id", "day"])
    table = grouped.agg(
        cohort=("cohort", "first"),
        n_valid=("valid", "size"),
        n_zone_a=("zone_a", "sum"),
        n_zone_a_failures=("zone_a_failure", "sum"),
        n_volt_watt_exposed=("volt_watt_exposed_interval", "sum"),
        n_volt_watt_failures=("volt_watt_failure", "sum"),
        n_zone_a_conformant=("zone_a_conformant", "sum"),
        **{
            f"n_volt_watt_{state}": (f"volt_watt_{state}", "sum")
            for state in VOLT_WATT_DAY_STATES
        },
        maximum_voltage=("voltage", "max"),
        **{f"n_{flag}": (flag, "sum") for flag in FLAG_COLUMNS},
    ).reset_index()
    table["exposure_group"] = numpy.select(
        [table["n_volt_watt_exposed"] > 0, table["n_zone_a"] > 0],
        ["both_exposed", "volt_var_only"],
        default="neither",
    )
    volt_var_share = table["n_zone_a_failures"] / table["n_zone_a"].where(
        table["n_zone_a"] > 0
    )
    volt_watt_share = table["n_volt_watt_failures"] / table[
        "n_volt_watt_exposed"
    ].where(table["n_volt_watt_exposed"] > 0)
    table["volt_var_day_outcome"] = numpy.where(
        table["n_zone_a"] > 0,
        numpy.where(volt_var_share <= SITE_THRESHOLD, "conformant", "non-conformant"),
        "not exposed",
    )
    table["volt_watt_day_outcome"] = numpy.where(
        table["n_volt_watt_exposed"] > 0,
        numpy.where(volt_watt_share <= SITE_THRESHOLD, "conformant", "non-conformant"),
        "not exposed",
    )
    return table


def fleet_summary(site_table: pandas.DataFrame) -> pandas.DataFrame:
    """
    Share of assessable sites conformant for each metric (one row per metric).
    Required response rate first (default metric).
    """
    metrics = [
        (
            "Volt-VAr",
            "required response rate (default)",
            "volt_var_required_response_rate_verdict",
        ),
        ("Volt-VAr", "conformance frequency", "volt_var_conformance_frequency_verdict"),
        (
            "Volt-Watt",
            "required response rate (default; needs the estimate)",
            "volt_watt_required_response_rate_verdict",
        ),
        (
            "Volt-Watt",
            "conformance frequency",
            "volt_watt_conformance_frequency_verdict",
        ),
        (
            "Volt-Watt",
            "required response rate, Milestone #3 tolerances (our counting on his limit)",
            "volt_watt_required_response_rate_milestone3_tolerances_verdict",
        ),
        (
            "Volt-Watt",
            "Milestone #3 GHI table (comparison; Milestone #3 rule)",
            "volt_watt_milestone3_verdict",
        ),
    ]
    rows = []
    for mode, metric, column in metrics:
        if column not in site_table.columns:  # tables saved before this metric
            continue
        verdicts = site_table[column].value_counts()
        assessable = int(
            verdicts.get("conformant", 0) + verdicts.get("non-conformant", 0)
        )
        rows.append(
            {
                "mode": mode,
                "metric": metric,
                "sites": int(len(site_table)),
                "assessable_sites": assessable,
                "conformant_sites": int(verdicts.get("conformant", 0)),
                "share_of_assessable_sites_conformant": (
                    verdicts.get("conformant", 0) / assessable
                )
                if assessable
                else numpy.nan,
            }
        )
    return pandas.DataFrame(rows)


#: Cells of the Milestone #3 limit, as for our ceiling (A2 cannot happen with
#: the floored estimate; kept so the counts add up).
MILESTONE3_CELLS = ("A1", "A2", "A3", "B1", "B2", "B3")

#: The interval cells of the Volt-Watt required response rate (exposed
#: intervals, our ceiling): output against the Volt-Watt ceiling, by estimate.
VOLT_WATT_CELLS = (
    (
        "A1",
        "output above the Volt-Watt ceiling, estimate above it",
        "n_volt_watt_nonconformant_confirmed",
    ),
    (
        "A2",
        "output above the Volt-Watt ceiling, estimate at or below it (cannot happen: floor)",
        None,
    ),
    (
        "A3",
        "output above the Volt-Watt ceiling, no estimate",
        "n_volt_watt_nonconformant_measured_only",
    ),
    (
        "B1",
        "output at or below the ceiling, estimate above it (Volt-Watt responded)",
        "n_volt_watt_conformant",
    ),
    (
        "B2",
        "output at or below the ceiling, estimate at or below it (no response required)",
        "n_volt_watt_not_required",
    ),
    (
        "B3",
        "output at or below the ceiling, no estimate (unknown)",
        "n_volt_watt_unknown",
    ),
)


def volt_watt_interval_cells(site_table: pandas.DataFrame) -> dict:
    """
    The Volt-Watt metrics side by side, pooled over all intervals of the table.

    Returns {"cells": the A1-B3 interval counts (our ceiling, exposed
    intervals), "rates": the pooled failure share of each metric and the
    cells it counts}. Rates:
      required response rate (headline)      (A1 + A3) / (A1 + A3 + B1)
      our ceiling, Milestone #3 counting      (A1 + A3) / (A1 + A3 + B1 + B3)
      Milestone #3 GHI table (his ceiling)   failures / (pass + failures), his own
                                             cells (V > 253 V, curve + 4%)
    """
    cells = pandas.DataFrame(
        [
            {
                "cell": cell,
                "meaning": meaning,
                "intervals": int(site_table[column].sum()) if column else 0,
            }
            for cell, meaning, column in VOLT_WATT_CELLS
        ]
    )
    count = dict(zip(cells["cell"], cells["intervals"]))
    failures = count["A1"] + count["A3"]
    rows = [
        {
            "metric": "required response rate (headline)",
            "failures": failures,
            "counted": failures + count["B1"],
            "cells counted": "A1, A3 (failures); B1 (passes)",
        },
        {
            "metric": "our ceiling with the Milestone #3 counting (B3 counted as passes)",
            "failures": failures,
            "counted": failures + count["B1"] + count["B3"],
            "cells counted": "A1, A3 (failures); B1, B3 (passes)",
        },
    ]
    if "n_volt_watt_milestone3_cell_A1" in site_table.columns:
        prefix = "n_volt_watt_milestone3_cell_"
        failures_m3 = int(
            site_table[[f"{prefix}A1", f"{prefix}A2", f"{prefix}A3"]].sum().sum()
        )
        rows.append(
            {
                "metric": "required response rate, Milestone #3 tolerances (our counting on his limit)",
                "failures": failures_m3,
                "counted": failures_m3 + int(site_table[f"{prefix}B1"].sum()),
                "cells counted": "A1, A2, A3 (failures); B1 (passes), on his limit",
            }
        )
    if "n_volt_watt_milestone3_failure" in site_table.columns:
        milestone3_failures = int(site_table["n_volt_watt_milestone3_failure"].sum())
        rows.append(
            {
                "metric": "Milestone #3 GHI table (his ceiling: curve at measured V + 4%, from 253 V)",
                "failures": milestone3_failures,
                "counted": milestone3_failures
                + int(site_table["n_volt_watt_milestone3_pass"].sum()),
                "cells counted": "his own: estimate above his limit or missing",
            }
        )
    rates = pandas.DataFrame(rows)
    rates["pooled_failure_share"] = rates["failures"] / rates["counted"].where(
        rates["counted"] > 0
    )
    return {"cells": cells, "rates": rates}


def verdict_crosstab(
    site_table: pandas.DataFrame,
    volt_var_column="volt_var_required_response_rate_verdict",
    volt_watt_column="volt_watt_conformance_frequency_verdict",
) -> pandas.DataFrame:
    """
    Sites by Volt-VAr verdict (rows) and Volt-Watt verdict (columns): both
    directions of the puzzle. Defaults: Volt-VAr on the required response rate
    (default metric); Volt-Watt on conformance frequency until the estimate is
    available (its required response rate is not assessable without it).
    """
    return pandas.crosstab(
        site_table[volt_var_column], site_table[volt_watt_column], margins=True
    )
