"""
Comparing available-power estimates through the assessment (notebook 07).
==============================================================================

The same month and sites are assessed once per estimate source (pipeline.run_month
with estimate_source=...), and the results are put side by side: the
Volt-Watt interval cells (A1-B3), the fleet verdicts, the verdict agreement
site by site, and the curtailment energy. Runs on a site list are saved under
a run label (pipeline.table_paths), so they never overwrite a whole-month run.
"""

from __future__ import annotations

import pandas

from vv_vw_joint.lib import curtailment, pipeline, summaries


def run_sources(
    month: str,
    settings,
    site_ids,
    sources,
    run_label: str,
    run: bool = True,
    chunks: int = 2,
) -> dict:
    """
    {source: the run's tables} for each estimate source, on the given sites.
    run=False reads the tables an earlier call saved.
    """
    runs = {}
    for source in sources:
        if run:
            pipeline.run_month(
                month,
                settings,
                chunks=chunks,
                estimate_source=source,
                run_label=run_label,
                site_ids=list(site_ids),
            )
        runs[source] = pipeline.read_month(
            month, settings, estimate_source=source, run_label=run_label
        )
    return runs


def fleet_comparison(runs: dict) -> pandas.DataFrame:
    """Assessable and conformant sites per metric (rows) and estimate (columns)."""
    parts = {}
    for source, tables in runs.items():
        summary = summaries.fleet_summary(tables["site_results"])
        summary.index = summary["mode"] + ": " + summary["metric"]
        parts[source] = summary.apply(
            lambda row: (
                f"{int(row['conformant_sites'])} of {int(row['assessable_sites'])}"
                + (
                    f" ({row['share_of_assessable_sites_conformant']:.0%})"
                    if row["assessable_sites"]
                    else ""
                )
            ),
            axis=1,
        )
    table = pandas.DataFrame(parts)
    table.index.name = "conformant of assessable sites"
    return table


def volt_watt_cells_comparison(runs: dict) -> pandas.DataFrame:
    """Volt-Watt interval cells A1-B3 (exposed intervals, our ceiling) per estimate."""
    columns = {}
    meanings = None
    for source, tables in runs.items():
        cells = summaries.volt_watt_interval_cells(tables["site_results"])["cells"]
        columns[source] = cells.set_index("cell")["intervals"]
        meanings = cells.set_index("cell")["meaning"]
    table = pandas.DataFrame(columns)
    table.insert(0, "meaning", meanings)
    return table


def volt_watt_rates_comparison(runs: dict) -> pandas.DataFrame:
    """Pooled Volt-Watt failure share of each metric per estimate."""
    columns = {}
    for source, tables in runs.items():
        rates = summaries.volt_watt_interval_cells(tables["site_results"])["rates"]
        columns[source] = rates.set_index("metric").apply(
            lambda row: f"{row['pooled_failure_share']:.0%} ({int(row['failures'])} of {int(row['counted'])})",
            axis=1,
        )
    return pandas.DataFrame(columns)


def curtailment_comparison(runs: dict) -> pandas.DataFrame:
    """Energy balance terms (MWh) per estimate."""
    columns = {}
    for source, tables in runs.items():
        if "site_curtailment" not in tables:
            continue
        balance = curtailment.energy_balance(tables["site_curtailment"])
        columns[source] = balance.set_index("term")["mwh"]
    return pandas.DataFrame(columns)


def verdict_agreement(
    runs: dict,
    first: str,
    second: str,
    column: str = "volt_watt_required_response_rate_verdict",
) -> pandas.DataFrame:
    """Sites by verdict under one estimate (rows) and another (columns)."""
    left = runs[first]["site_results"].set_index("site_id")[column].rename(first)
    right = runs[second]["site_results"].set_index("site_id")[column].rename(second)
    joined = pandas.concat([left, right], axis=1).fillna("no result")
    return pandas.crosstab(joined[first], joined[second], margins=True)


def busiest_volt_watt_days(
    site_days: pandas.DataFrame, count: int = 5
) -> pandas.DataFrame:
    """The site-days with the most Volt-Watt-exposed intervals."""
    shown = [
        column
        for column in (
            "site_id",
            "day",
            "maximum_voltage",
            "n_volt_watt_exposed",
            "n_volt_watt_failures",
            "n_volt_watt_conformant",
            "n_volt_watt_unknown",
            "n_with_estimate",
            "binding_limit_volt_watt_loss_kwh",
        )
        if column in site_days.columns
    ]
    return (
        site_days.sort_values("n_volt_watt_exposed", ascending=False)
        .head(count)[shown]
        .reset_index(drop=True)
    )


def coverage_on_exposed(
    intervals: pandas.DataFrame, estimates: dict, exposure_voltage: float = 255.65
) -> pandas.DataFrame:
    """
    Share of valid Volt-Watt-exposed intervals (voltage above the ceiling's
    start, 255.65 V with the Solar Analytics tolerances) and of valid daytime
    intervals (P above 5% of the rating) with each estimate.
    """
    valid = intervals.loc[intervals["all_circuits_present"].eq(True)]
    groups = {
        "Volt-Watt exposed": valid.loc[valid["voltage"] > exposure_voltage],
        "daytime (P > 5% of rating)": valid.loc[
            valid["active_power"] > 0.05 * valid["rating"]
        ],
    }
    rows = {}
    for label, group in groups.items():
        keys = group[["site_id", "t_aest"]]
        row = {"intervals": len(keys)}
        for name, frame in estimates.items():
            merged = keys.merge(
                frame[["site_id", "t_aest", "available_power_estimate"]],
                on=["site_id", "t_aest"],
                how="left",
            )
            row[name] = merged["available_power_estimate"].notna().mean()
        rows[label] = row
    return pandas.DataFrame(rows).T
