"""
Site-and-day explorer helpers (notebook 03).
==============================================================================

    candidate_site_days(site_days, exposure_group, volt_var_outcome, volt_watt_outcome)
        filter summaries.site_day_table to the kind of day you want to look at
    day_table(assessed_day)
        one row per timestamp, readable column names, powers in % of the rating:
        what was measured, what each mode required, whether it was met, and
        the flags
    save_day_table(table, site_id, day)
        writes the table to %LOCALAPPDATA%/ciccada/vv_vw_joint/day_tables/ (xlsx),
        outside the repository (it holds a site ID and site-level results)

Site IDs are never written in code or in the repository: they come from the
data (the site-day table) or from %LOCALAPPDATA%/ciccada/example_sites.json.
"""

from __future__ import annotations

import pandas

from vv_vw_joint.lib import _paths
from vv_vw_joint.lib.attribution import attribute_curtailment

EXPOSURE_GROUPS = ("volt_var_only", "both_exposed", "neither")
DAY_OUTCOMES = ("conformant", "non-conformant", "not exposed")


def candidate_site_days(
    site_days: pandas.DataFrame,
    exposure_group: str | None = "both_exposed",
    volt_var_outcome: str | None = None,
    volt_watt_outcome: str | None = None,
    cohort: str | None = None,
    minimum_volt_watt_exposed: int = 0,
) -> pandas.DataFrame:
    """
    Site-days matching the choices (None = any), most exposed first:
    exposure_group in EXPOSURE_GROUPS; outcomes in DAY_OUTCOMES; cohort '1P' / '3P'.
    """
    selection = site_days
    if exposure_group is not None:
        selection = selection.loc[selection["exposure_group"] == exposure_group]
    if volt_var_outcome is not None:
        selection = selection.loc[selection["volt_var_day_outcome"] == volt_var_outcome]
    if volt_watt_outcome is not None:
        selection = selection.loc[
            selection["volt_watt_day_outcome"] == volt_watt_outcome
        ]
    if cohort is not None:
        selection = selection.loc[selection["cohort"] == cohort]
    selection = selection.loc[
        selection["n_volt_watt_exposed"] >= minimum_volt_watt_exposed
    ]
    return selection.sort_values(
        ["n_volt_watt_exposed", "n_zone_a"], ascending=False
    ).reset_index(drop=True)


#: Kinds of site-day to look at in notebook 03 (find_case_days). A mode is
#: "working" on a day when it responded as required, "failing" when it did not.
#:   Volt-VAr working: the day's Volt-VAr outcome is conformant (zone A
#:     intervals, at most 10% outside the band).
#:   Volt-VAr failing: the day's Volt-VAr outcome is non-conformant.
#:   Volt-Watt working / failing: the day's Volt-Watt failure share, failures
#:     (P above the ceiling) / (intervals with the estimate above the ceiling
#:     + measured-only failures), is at most / above 10% (the same 10% rule
#:     as Volt-VAr), with at least VOLT_WATT_MIN_REQUIRED_PER_DAY intervals
#:     where a response was required (an option; default 1). Tables from
#:     runs before the per-day Volt-Watt counts:
#:     working = Volt-Watt set a curtailment and P never went above the
#:     ceiling; failing = any P above the ceiling.
#: CASES_NEEDING_ESTIMATE lists the cases that need the available-power
#: estimate (ESTIMATE_SOURCE).
CASES = {
    "both_working_with_curtailment": "both modes working, and the two require curtailment",
    "volt_var_working_volt_watt_failing": "Volt-VAr working, Volt-Watt failing",
    "volt_watt_working_volt_var_failing": "Volt-Watt working, Volt-VAr failing",
    "both_failing": "both modes failing (Volt-VAr non-conformant, P above the Volt-Watt ceiling)",
    "volt_var_sets_curtailment": "the power circle limit (Volt-VAr) sets a curtailment, largest first",
    "volt_watt_sets_curtailment": "the Volt-Watt cap sets a curtailment, largest first",
    "should_have_curtailed": "P above what the two modes allow, largest first",
    "volt_var_ok_if_volt_watt_had_acted": "Volt-VAr fails only because Volt-Watt did not lower P",
    "active_power_priority": "Q trimmed instead of P at the rating (active-power priority suspected)",
}


#: A mode is working on a day when at most this share of its required
#: responses failed (the 10% rule of the site verdicts).
DAY_FAILURE_THRESHOLD = 0.10

#: Default minimum number of intervals in a day where a Volt-Watt response
#: was required (estimate above the ceiling) for the day to count as
#: "Volt-Watt working". Kept at 1 for now; raise it (e.g. 6) to ignore days
#: with only a brief exposure.
VOLT_WATT_MIN_REQUIRED_PER_DAY = 1


def _volt_watt_day_required(site_days: pandas.DataFrame) -> pandas.Series:
    """Intervals per day where a Volt-Watt response was required."""
    return (
        site_days["n_volt_watt_conformant"]
        + site_days["n_volt_watt_nonconformant_confirmed"]
    )


def _volt_watt_day_failure_share(site_days: pandas.DataFrame) -> pandas.Series:
    """Volt-Watt failures / (response required + measured-only failures), per day."""
    required = _volt_watt_day_required(site_days)
    denominator = required + site_days["n_volt_watt_nonconformant_measured_only"]
    share = site_days["n_volt_watt_failures"] / denominator.where(denominator > 0)
    return share.where(required > 0)


CASES_NEEDING_ESTIMATE = (
    "both_working_with_curtailment",
    "volt_watt_working_volt_var_failing",
    "volt_var_sets_curtailment",
    "volt_watt_sets_curtailment",
    "should_have_curtailed",
)


def _volt_watt_working(
    site_days: pandas.DataFrame,
    min_volt_watt_required: int = VOLT_WATT_MIN_REQUIRED_PER_DAY,
) -> pandas.Series:
    """
    Volt-Watt responded as required on the day (see CASES), with at least
    min_volt_watt_required intervals where a response was required.
    """
    if min_volt_watt_required < 1:
        raise ValueError("min_volt_watt_required must be at least 1")
    if "n_volt_watt_conformant" in site_days.columns:
        share = _volt_watt_day_failure_share(site_days)
        enough = _volt_watt_day_required(site_days) >= min_volt_watt_required
        return (share <= DAY_FAILURE_THRESHOLD).fillna(False) & enough
    loss = site_days.get("binding_limit_volt_watt_loss_kwh")
    if loss is None:
        return pandas.Series(False, index=site_days.index)
    return (loss > 0) & (site_days["n_volt_watt_failures"] == 0)


def _volt_watt_failing(site_days: pandas.DataFrame) -> pandas.Series:
    """Volt-Watt did not respond as required on the day (see CASES)."""
    if "n_volt_watt_conformant" in site_days.columns:
        share = _volt_watt_day_failure_share(site_days)
        measured_only_day = share.isna() & (
            site_days["n_volt_watt_nonconformant_measured_only"] > 0
        )
        return (share > DAY_FAILURE_THRESHOLD).fillna(False) | measured_only_day
    return site_days["n_volt_watt_failures"] > 0


def find_case_days(
    site_days: pandas.DataFrame,
    case: str,
    cohort: str | None = None,
    min_volt_watt_required: int = VOLT_WATT_MIN_REQUIRED_PER_DAY,
) -> pandas.DataFrame:
    """
    Site-days of one kind (CASES), most telling first, with the columns that
    show why each day matched. min_volt_watt_required: the fewest intervals
    with a Volt-Watt response required for a day to count as "Volt-Watt
    working" (default 1). Cases needing the estimate return nothing (with
    a ValueError) if the site-day table has no curtailment columns.
    """
    if case not in CASES:
        raise ValueError(f"case must be one of {sorted(CASES)}")
    needs_estimate = case in CASES_NEEDING_ESTIMATE
    if needs_estimate and "joint_loss_kwh" not in site_days.columns:
        raise ValueError(
            f"Case '{case}' needs the estimate: set ESTIMATE_SOURCE and use the "
            "tables of a run with it (notebook 04)."
        )
    days = site_days if cohort is None else site_days.loc[site_days["cohort"] == cohort]
    if "n_volt_watt_conformant" in days.columns:
        days = days.assign(n_volt_watt_required_response=_volt_watt_day_required(days))
    volt_var_working = days["volt_var_day_outcome"] == "conformant"
    volt_var_failing = days["volt_var_day_outcome"] == "non-conformant"
    volt_watt_working = _volt_watt_working(days, min_volt_watt_required)
    volt_watt_failing = _volt_watt_failing(days)
    if case == "both_working_with_curtailment":
        chosen, order = (
            volt_var_working & volt_watt_working & (days["joint_loss_kwh"] > 0),
            "joint_loss_kwh",
        )
    elif case == "volt_var_working_volt_watt_failing":
        chosen, order = volt_var_working & volt_watt_failing, "n_volt_watt_failures"
    elif case == "volt_watt_working_volt_var_failing":
        chosen, order = (
            volt_var_failing & volt_watt_working,
            "binding_limit_volt_watt_loss_kwh",
        )
    elif case == "both_failing":
        chosen, order = volt_var_failing & volt_watt_failing, "n_volt_watt_failures"
    elif case == "volt_var_sets_curtailment":
        chosen, order = (
            days["binding_limit_volt_var_loss_kwh"] > 0,
            "binding_limit_volt_var_loss_kwh",
        )
    elif case == "volt_watt_sets_curtailment":
        chosen, order = (
            days["binding_limit_volt_watt_loss_kwh"] > 0,
            "binding_limit_volt_watt_loss_kwh",
        )
    elif case == "should_have_curtailed":
        chosen, order = (
            days["should_have_curtailed_but_did_not_kwh"] > 0,
            "should_have_curtailed_but_did_not_kwh",
        )
    elif case == "volt_var_ok_if_volt_watt_had_acted":
        chosen, order = (
            days["n_volt_var_conformant_if_volt_watt_had_acted"] > 0,
            "n_volt_var_conformant_if_volt_watt_had_acted",
        )
    else:  # active_power_priority
        chosen, order = (
            days["n_active_power_priority_suspect"] > 0,
            "n_active_power_priority_suspect",
        )
    shown = [
        column
        for column in (
            "site_id",
            "day",
            "cohort",
            "maximum_voltage",
            "volt_var_day_outcome",
            "n_zone_a",
            "n_zone_a_failures",
            "n_volt_watt_exposed",
            "n_volt_watt_failures",
            "n_volt_watt_conformant",
            "n_volt_watt_required_response",
            "n_with_estimate",
            "available_energy_kwh",
            "joint_loss_kwh",
            "binding_limit_volt_var_loss_kwh",
            "binding_limit_volt_watt_loss_kwh",
            "should_have_curtailed_but_did_not_kwh",
            "over_curtailment_kwh",
            "n_volt_var_conformant_if_volt_watt_had_acted",
            "n_active_power_priority_suspect",
        )
        if column in days.columns
    ]
    return (
        days.loc[chosen, shown]
        .sort_values(order, ascending=False)
        .reset_index(drop=True)
    )


def case_counts(
    site_days: pandas.DataFrame,
    cohort: str | None = None,
    min_volt_watt_required: int = VOLT_WATT_MIN_REQUIRED_PER_DAY,
) -> pandas.DataFrame:
    """How many site-days match each case (cases needing the estimate need its columns)."""
    rows = []
    for case, description in CASES.items():
        try:
            count = len(find_case_days(site_days, case, cohort, min_volt_watt_required))
        except ValueError:
            count = None
        rows.append(
            {
                "case": case,
                "site_days": count,
                "needs_estimate": case in CASES_NEEDING_ESTIMATE,
                "description": description,
            }
        )
    return pandas.DataFrame(rows)


def day_curtailment(assessed_day: pandas.DataFrame, settings) -> pandas.DataFrame:
    """
    The day's curtailment energy (kWh) and estimate coverage, by method, for
    one assessed site-day (needs the estimate; zeros without it).
    """
    from vv_vw_joint.lib import curtailment

    site = curtailment.site_curtailment(
        assessed_day, settings, by=("site_id", "day")
    ).iloc[0]
    rows = {
        "intervals (valid)": site["n_valid"],
        "intervals with an estimate": site["n_with_estimate"],
        "available energy, from the estimate capped at the rating (kWh)": site[
            "available_energy"
        ],
        "measured energy (kWh)": site["measured_energy"],
        "clipped, estimate above the rating (kWh)": site["clipped_energy"],
        "curtailment required by the two modes (kWh)": site["joint_loss"],
        "  set by Volt-VAr, binding limit (kWh)": site["binding_limit_volt_var_loss"],
        "  set by Volt-Watt, binding limit (kWh)": site["binding_limit_volt_watt_loss"],
        "Volt-VAr alone (kWh)": site["volt_var_alone_loss"],
        "Volt-Watt alone (kWh)": site["volt_watt_alone_loss"],
        "over-curtailment, P below expected (kWh; includes estimate error)": site[
            "over_curtailment"
        ],
        "should have curtailed, P above expected (kWh)": site[
            "should_have_curtailed_but_did_not"
        ],
    }
    return pandas.Series(rows, name="value").to_frame()


#: Rows of the site summary: (section, label, column, format). Columns are
#: those of summaries.site_results.
SITE_SUMMARY_ROWS = (
    ("Data", "cohort (PV circuits)", "cohort", "text"),
    ("Data", "valid intervals", "n_valid", "count"),
    (
        "Volt-VAr",
        "intervals where a response was required (zone A)",
        "volt_var_n_A",
        "count",
    ),
    (
        "Volt-VAr",
        "share of valid intervals in zone A",
        "volt_var_voltage_exposure",
        "share",
    ),
    (
        "Volt-VAr",
        "required response rate: failure share of zone A (+ failing zone C)",
        "volt_var_required_response_nonconformance_rate",
        "share",
    ),
    (
        "Volt-VAr",
        "required response rate verdict (failure share <= 10%; >= 10 zone A intervals)",
        "volt_var_required_response_rate_verdict",
        "text",
    ),
    (
        "Volt-VAr",
        "conformance frequency (1 - failures / valid intervals)",
        "volt_var_conformance_frequency",
        "share",
    ),
    (
        "Volt-VAr",
        "conformance frequency verdict (>= 90%; >= 288 valid intervals)",
        "volt_var_conformance_frequency_verdict",
        "text",
    ),
    (
        "Volt-Watt",
        "exposed intervals (above the tolerant start, 255.65 V)",
        "n_volt_watt_exposed",
        "count",
    ),
    (
        "Volt-Watt",
        "  A1 output above the ceiling, estimate above it",
        "n_volt_watt_nonconformant_confirmed",
        "count",
    ),
    (
        "Volt-Watt",
        "  A3 output above the ceiling, no estimate",
        "n_volt_watt_nonconformant_measured_only",
        "count",
    ),
    (
        "Volt-Watt",
        "  B1 output at or below the ceiling, estimate above it (responded)",
        "n_volt_watt_conformant",
        "count",
    ),
    (
        "Volt-Watt",
        "  B2 output at or below the ceiling, estimate at or below it (not required)",
        "n_volt_watt_not_required",
        "count",
    ),
    (
        "Volt-Watt",
        "  B3 output at or below the ceiling, no estimate (unknown)",
        "n_volt_watt_unknown",
        "count",
    ),
    (
        "Volt-Watt",
        "estimate above the ceiling (A1 + B1; >= 10 needed for a verdict)",
        "n_volt_watt_response_required",
        "count",
    ),
    (
        "Volt-Watt",
        "required response rate: (A1 + A3) / (A1 + A3 + B1)",
        "volt_watt_required_response_rate",
        "share",
    ),
    (
        "Volt-Watt",
        "required response rate verdict (<= 10%)",
        "volt_watt_required_response_rate_verdict",
        "text",
    ),
    (
        "Volt-Watt",
        "conformance frequency (1 - (A1 + A3) / valid intervals)",
        "volt_watt_conformance_frequency",
        "share",
    ),
    (
        "Volt-Watt",
        "conformance frequency verdict (>= 90%; >= 288 valid intervals)",
        "volt_watt_conformance_frequency_verdict",
        "text",
    ),
    (
        "Volt-Watt, Milestone #3 tolerances",
        "  A1 + A2 + A3 output above his limit",
        "milestone3_failures",
        "count",
    ),
    (
        "Volt-Watt, Milestone #3 tolerances",
        "  B1 output at or below his limit, estimate above it",
        "n_volt_watt_milestone3_cell_B1",
        "count",
    ),
    (
        "Volt-Watt, Milestone #3 tolerances",
        "  B2 output at or below his limit, estimate at or below it",
        "n_volt_watt_milestone3_cell_B2",
        "count",
    ),
    (
        "Volt-Watt, Milestone #3 tolerances",
        "  B3 output at or below his limit, no estimate",
        "n_volt_watt_milestone3_cell_B3",
        "count",
    ),
    (
        "Volt-Watt, Milestone #3 tolerances",
        "required response rate: failures / (failures + B1)",
        "volt_watt_required_response_rate_milestone3_tolerances",
        "share",
    ),
    (
        "Volt-Watt, Milestone #3 tolerances",
        "verdict (<= 10%; >= 10 intervals with the estimate above his limit)",
        "volt_watt_required_response_rate_milestone3_tolerances_verdict",
        "text",
    ),
    (
        "Volt-Watt, Milestone #3",
        "intervals counted (V > 253 V; estimate above his limit or missing)",
        None,
        "count",
    ),
    (
        "Volt-Watt, Milestone #3",
        "failures (output above the curve at measured V + 4%)",
        "n_volt_watt_milestone3_failure",
        "count",
    ),
    (
        "Volt-Watt, Milestone #3",
        "failure share",
        "volt_watt_milestone3_failure_share",
        "share",
    ),
    (
        "Volt-Watt, Milestone #3",
        "verdict (<= 10%; no minimum)",
        "volt_watt_milestone3_verdict",
        "text",
    ),
    (
        "Flags",
        "Volt-Watt changed the Volt-VAr band",
        "n_volt_watt_changed_volt_var_band",
        "count",
    ),
    (
        "Flags",
        "Volt-VAr conformant if Volt-Watt had acted",
        "n_volt_var_conformant_if_volt_watt_had_acted",
        "count",
    ),
    (
        "Flags",
        "active-power priority suspected",
        "n_active_power_priority_suspect",
        "count",
    ),
    ("Flags", "trip suspected", "n_trip_suspect", "count"),
)


def _summary_value(row, column, kind):
    """One cell of the site summary (None when the column is missing or empty)."""
    if column == "milestone3_failures":
        if "n_volt_watt_milestone3_cell_A1" not in row:
            return None
        return int(
            sum(
                row[f"n_volt_watt_milestone3_cell_{cell}"]
                for cell in ("A1", "A2", "A3")
            )
        )
    if column is None:  # Milestone #3 intervals counted
        if "n_volt_watt_milestone3_pass" not in row:
            return None
        return int(
            row["n_volt_watt_milestone3_pass"] + row["n_volt_watt_milestone3_failure"]
        )
    if column not in row or pandas.isna(row[column]):
        return None
    value = row[column]
    if kind == "count":
        return int(value)
    if kind == "share":
        return round(float(value), 3)
    return value


def available_months(
    settings,
    sample=None,
    estimate_source: str | None = None,
    run_label: str | None = None,
    first: str = "2020-01",
    last: str = "2030-12",
) -> list[str]:
    """The months with a saved run (site-day table) for these choices."""
    from vv_vw_joint.lib import pipeline

    months = [str(period) for period in pandas.period_range(first, last, freq="M")]
    return [
        month
        for month in months
        if pipeline.table_paths(month, settings, sample, estimate_source, run_label)[
            "site_days"
        ].exists()
    ]


def months_from(choice, settings, sample=None, estimate_source=None, run_label=None):
    """MONTHS in notebook 03: "all", one month ("2024-01"), or a list of months."""
    if choice == "all":
        months = available_months(settings, sample, estimate_source, run_label)
        if not months:
            raise FileNotFoundError("No saved runs for these choices.")
        return months
    return [choice] if isinstance(choice, str) else list(choice)


def read_site_days(
    months, settings, sample=None, estimate_source=None, run_label=None
) -> pandas.DataFrame:
    """
    The saved site-day tables of several months, stacked, with compact column
    types (smaller integers, float32, text as categories) to save memory.
    """
    from vv_vw_joint.lib import pipeline

    frames = []
    for month in months:
        table = pipeline.read_month(
            month,
            settings,
            sample,
            estimate_source=estimate_source,
            run_label=run_label,
        )["site_days"]
        frames.append(_compact(table.assign(month=month)))
    stacked = pandas.concat(frames, ignore_index=True)
    for column in stacked.select_dtypes("object").columns:
        if column != "day":
            stacked[column] = stacked[column].astype("category")
    return stacked


def _compact(table: pandas.DataFrame) -> pandas.DataFrame:
    """Smaller number types (counts fit in 32 bits or less; energies in float32)."""
    for column in table.select_dtypes("integer").columns:
        if column != "site_id":
            table[column] = pandas.to_numeric(table[column], downcast="integer")
    for column in table.select_dtypes("float").columns:
        table[column] = table[column].astype("float32")
    for column in table.select_dtypes("object").columns:
        if column != "day":
            table[column] = table[column].astype("category")
    return table


def site_summary(
    month_row,
    assessed_day: pandas.DataFrame,
    month: str,
    period_row=None,
    period_label: str | None = None,
) -> pandas.DataFrame:
    """
    The site's results for the month (from the saved site results) next to
    the same results for the day shown (computed from the assessed day with
    the same rules), and optionally for a whole period first (period_row:
    the site's pooled results over several months). Day verdicts use the same minimums, so most are "not
    assessable" on a single day; the counts are what matter there.
    """
    from vv_vw_joint.lib.summaries import site_results

    day_rows = site_results(assessed_day, by=("site_id", "day"))
    day_row = day_rows.iloc[0] if len(day_rows) else pandas.Series(dtype=object)
    if isinstance(month_row, pandas.DataFrame):
        month_row = month_row.iloc[0] if len(month_row) else pandas.Series(dtype=object)
    day_label = str(day_row.get("day", "day"))
    if isinstance(period_row, pandas.DataFrame):
        period_row = period_row.iloc[0] if len(period_row) else None
    rows = []
    for section, label, column, kind in SITE_SUMMARY_ROWS:
        row = {"section": section, "measure": label}
        if period_row is not None:
            row[period_label or "all months"] = _summary_value(period_row, column, kind)
        row[month] = _summary_value(month_row, column, kind)
        row[day_label] = _summary_value(day_row, column, kind)
        rows.append(row)
    return pandas.DataFrame(rows).set_index(["section", "measure"])


def _percent(values, rating):
    return 100.0 * values / rating


#: Readable names of the estimate sources, for tables and plot legends.
ESTIMATE_LABELS = {
    "stage1_ghi": "Stage 1 GHI model",
    "pvlib_bom": "pvlib + BoM",
    "pvlib_bom_raw": "pvlib + BoM, raw",
    "pvlib_bom_stage1_rules": "pvlib + BoM, Stage 1 rules",
    "pvlib_bom_clear_intervals": "pvlib + BoM, clear intervals",
    "pvlib_bom_no_filters": "pvlib + BoM, no filters",
}


def estimate_label(source: str | None) -> str:
    """Readable name of an estimate source (the source name itself if unknown)."""
    if source is None:
        return "no estimate"
    return ESTIMATE_LABELS.get(source, source)


def day_table(
    assessed_day: pandas.DataFrame, estimate_source: str | None = "stage1_ghi"
) -> pandas.DataFrame:
    """
    One row per timestamp of one site-day (joint_state.assess_intervals output),
    with readable names. Powers in % of the rating; reactive power in
    generator convention (+ supplying, - absorbing). estimate_source names the
    estimate column.
    """
    rating = assessed_day["rating"]
    table = pandas.DataFrame(
        {
            "time (AEST)": pandas.to_datetime(assessed_day["t_aest"]).dt.strftime(
                "%H:%M"
            ),
            "valid": assessed_day["valid"],
            "voltage (V)": assessed_day["voltage"].round(1),
            "active power P (%)": _percent(assessed_day["active_power"], rating).round(
                1
            ),
            "reactive power Q (%)": _percent(
                assessed_day["reactive_power"], rating
            ).round(1),
            "apparent power S (%)": _percent(
                (
                    assessed_day["active_power"] ** 2
                    + assessed_day["reactive_power"] ** 2
                )
                ** 0.5,
                rating,
            ).round(1),
            # Volt-VAr
            "Volt-VAr zone": assessed_day["volt_var_zone"],
            "Volt-VAr curve Q (%)": _percent(
                assessed_day["volt_var_curve"], rating
            ).round(1),
            "accepted Q at measured P: low (%)": _percent(
                assessed_day["volt_var_band_lower_measured_power"], rating
            ).round(1),
            "accepted Q at measured P: high (%)": _percent(
                assessed_day["volt_var_band_upper_measured_power"], rating
            ).round(1),
            "Volt-VAr category": assessed_day["volt_var_category"],
            "Volt-VAr state": assessed_day["volt_var_state"],
            "accepted Q at expected P: low (%)": _percent(
                assessed_day["volt_var_band_lower_expected_power"], rating
            ).round(1),
            "accepted Q at expected P: high (%)": _percent(
                assessed_day["volt_var_band_upper_expected_power"], rating
            ).round(1),
            "Volt-VAr category at expected P": assessed_day[
                "volt_var_category_at_expected_power"
            ],
            "Volt-Watt changed the Volt-VAr band": assessed_day[
                "volt_watt_changed_volt_var_band"
            ],
            "Volt-VAr conformant if Volt-Watt had acted": assessed_day[
                "volt_var_conformant_if_volt_watt_had_acted"
            ],
            # Volt-Watt
            "Volt-Watt cap, no tolerance (%)": _percent(
                assessed_day["volt_watt_cap"], rating
            ).round(1),
            "Volt-Watt ceiling, with tolerances (%)": _percent(
                assessed_day["volt_watt_ceiling"], rating
            ).round(1),
            "Volt-Watt state": assessed_day["volt_watt_state"],
            "Milestone #3 Volt-Watt limit, curve at measured V + 4% (%)": _percent(
                assessed_day["volt_watt_milestone3_limit"], rating
            ).round(1),
            "Milestone #3 Volt-Watt state (Milestone #3 GHI rule)": assessed_day[
                "volt_watt_milestone3_state"
            ],
            # Joint
            "power circle limit (%)": _percent(
                assessed_day["circle_limit"], rating
            ).round(1),
            f"available power estimate, {estimate_label(estimate_source)} (%)": _percent(
                assessed_day["available_power_estimate"], rating
            ).round(1),
            "clipped power (%)": _percent(assessed_day["clipped_power"], rating).round(
                1
            ),
            "expected P (%)": _percent(
                assessed_day["expected_active_power"], rating
            ).round(1),
            "expected P without estimate (%)": _percent(
                assessed_day["expected_active_power_without_estimate"], rating
            ).round(1),
            "limit that sets P": assessed_day["binding_limit"],
            # Flags
            "trip suspected": assessed_day["trip_suspect"],
            "off after trip": assessed_day["off_after_trip"],
            "ramp after trip": assessed_day["ramp_after_trip"],
            "active-power priority suspected": assessed_day[
                "active_power_priority_suspect"
            ],
        }
    )
    if assessed_day["available_power"].notna().any():
        split = attribute_curtailment(
            assessed_day["available_power"].to_numpy(dtype=float),
            assessed_day["circle_limit"].to_numpy(dtype=float),
            assessed_day["volt_watt_cap"].to_numpy(dtype=float),
            measured_active_power=assessed_day["active_power"].to_numpy(dtype=float),
            circle_for_alone=assessed_day[
                "circle_limit_required_reactive_power"
            ].to_numpy(dtype=float),
            rating=rating.to_numpy(dtype=float),
        )
        split.index = assessed_day.index
        for label, column in (
            ("curtailment required (%)", "joint_loss"),
            ("  set by Volt-VAr, binding (%)", "binding_limit_volt_var_loss"),
            ("  set by Volt-Watt, binding (%)", "binding_limit_volt_watt_loss"),
            ("Volt-VAr alone (%)", "volt_var_alone_loss"),
            ("Volt-Watt alone (%)", "volt_watt_alone_loss"),
            ("over-curtailment, P below expected (%)", "over_curtailment"),
            (
                "should have curtailed, P above expected (%)",
                "should_have_curtailed_but_did_not",
            ),
        ):
            table[label] = _percent(split[column], rating).round(1)
    return table


#: Site metadata shown by site_metadata_table, with readable labels, in order.
#: Latitude and longitude are added only with include_coordinates=True
#: (they can pinpoint a home; notebook outputs are stripped before commits).
SITE_METADATA_LABELS = {
    "state": "state",
    "postcode": "postcode",
    "dnsp_name": "network (DNSP)",
    "manufacturer": "inverter manufacturer",
    "model": "inverter model",
    "inverter_count": "number of inverters",
    "n_pv_phases": "PV phases (circuits)",
    "n_load_phases": "load phases",
    "ac_capacity_kw": "AC capacity, recorded (kW)",
    "dc_capacity_kw": "DC capacity (panels), recorded (kW)",
    "s_99": "s_99, 99th percentile of apparent power (kVA)",
    "export_limit_kw": "export limit, user-entered (kW)",
    "flex_export_detected": "flexible export detected (flat-P heuristic)",
    "pv_install_date": "PV install date",
    "monitoring_start": "monitoring start",
    "first_seen": "first seen in the data",
    "last_seen": "last seen in the data",
}


def site_metadata_table(
    site_id, settings=None, include_coordinates: bool = False
) -> pandas.DataFrame:
    """
    One site's metadata from the local store (ami_site_metadata.parquet), one
    row per field with readable labels, plus the DC/AC ratio, s_99 over the AC
    capacity, the rating the settings use, and whether the export-limit
    exclusion in the settings would drop the site.
    include_coordinates: also show latitude and longitude (off by default).
    """
    from vv_vw_joint.lib import data

    metadata = data.site_metadata()
    row = metadata.loc[metadata["site_id"] == int(site_id)]
    if row.empty:
        raise ValueError(f"Site {site_id} is not in the local site metadata.")
    site = row.iloc[0]
    values = {
        label: site[column]
        for column, label in SITE_METADATA_LABELS.items()
        if column in row.columns
    }
    if include_coordinates:
        values["latitude"] = site.get("latitude")
        values["longitude"] = site.get("longitude")
    ac_capacity = site.get("ac_capacity_kw")
    if ac_capacity and ac_capacity > 0:
        values["DC/AC ratio"] = round(float(site["dc_capacity_kw"]) / ac_capacity, 2)
        values["s_99 / AC capacity"] = round(float(site["s_99"]) / ac_capacity, 2)
    if settings is not None:
        values["rating used (settings.rating_basis)"] = (
            f"{settings.rating_basis} = {site[data._rating_column(settings)]}"
        )
        excluded = bool(data.export_limited_sites(row, settings).iloc[0])
        values["excluded as export-limited (settings)"] = excluded
    return pandas.Series(values, name="value").to_frame()


def save_day_table(
    table: pandas.DataFrame, site_id, day: str, summary: dict | None = None
):
    """
    Save the day table (and an optional one-row summary sheet) as xlsx in
    %LOCALAPPDATA%/ciccada/vv_vw_joint/day_tables/. Returns the path.
    """
    folder = _paths.output_directory("day_tables", create=True)
    path = folder / f"day_table_{site_id}_{day}.xlsx"
    with pandas.ExcelWriter(path) as writer:
        table.to_excel(writer, sheet_name="timestamps", index=False)
        if summary:
            pandas.DataFrame([summary]).T.rename(columns={0: "value"}).to_excel(
                writer, sheet_name="site summary"
            )
    return path
