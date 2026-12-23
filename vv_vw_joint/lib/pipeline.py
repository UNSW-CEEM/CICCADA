"""
Month runs: load, assess and summarise in chunks of sites (notebooks 02 and 04).
==============================================================================

A full month at 5-minute resolution is too large to hold interval by interval
(about 8,900 intervals x thousands of sites), so sites are processed in chunks
(a reproducible split on site_id) and only the site-level results and the
site-day table are kept.

Outputs are written outside the repository, to
    %LOCALAPPDATA%/ciccada/vv_vw_joint/tables/
with the month, the data source preset and the sample in the file name, so
notebook 03 can read them back.

With an available-power estimate (estimate_source, phase 3) the Volt-Watt
required response rate becomes assessable, and the curtailment tables
(lib/curtailment.py) are written too: site_curtailment (per site and month)
and the curtailment columns of the site-day table. Runs with and without the
estimate are saved under different names.
"""

from __future__ import annotations

import json
import time

import pandas

from vv_vw_joint.lib import _paths, curtailment, data, estimate, joint_state, summaries
from vv_vw_joint.lib.settings import JointSettings


def _sample_label(sample: tuple[int, int] | None, run_label: str | None = None) -> str:
    """'all_sites', 'sample_<divisor>_<remainder>', or a run label (e.g. a site list)."""
    if run_label is not None:
        if run_label == "all_sites" or run_label.startswith("sample_"):
            raise ValueError("run_label must not look like a sample label")
        return run_label
    return "all_sites" if sample is None else f"sample_{sample[0]}_{sample[1]}"


def _tolerance_label(settings: JointSettings) -> str:
    """
    "" for the preset's own tolerances and zone rule; otherwise a label, so a
    run with changed tolerances never overwrites the preset's tables.
    """
    from vv_vw_joint.lib.settings import PRESETS

    preset = PRESETS.get(settings.data_source)
    if preset is None:
        return ""
    label = ""
    tolerances = (
        settings.reactive_power_tolerance,
        settings.active_power_tolerance,
        settings.voltage_tolerance,
    )
    if tolerances != (
        preset.reactive_power_tolerance,
        preset.active_power_tolerance,
        preset.voltage_tolerance,
    ):
        label += "_tolerances_q{:g}_p{:g}_v{:g}".format(*(100 * t for t in tolerances))
    if settings.volt_var_zone_rule != preset.volt_var_zone_rule:
        label += f"_zone_rule_{settings.volt_var_zone_rule}"
    return label


def table_paths(
    month: str,
    settings: JointSettings,
    sample: tuple[int, int] | None = None,
    estimate_source: str | None = None,
    run_label: str | None = None,
) -> dict:
    """
    Where run_month writes (and notebooks 03 and 04 read) its tables.
    run_label names a run on a chosen site list (site_ids=...) in place of the
    sample label, so it never overwrites a whole-month run.
    """
    folder = _paths.output_directory("tables")
    stem = (
        f"02_{month}_{settings.data_source}_{settings.rating_basis}_"
        f"{_sample_label(sample, run_label)}"
    )
    stem += _tolerance_label(settings)
    if settings.volt_var_band_power != "measured":
        stem += f"_band_at_{settings.volt_var_band_power}_power"
    if settings.circle_reactive_power != "measured":
        stem += f"_circle_{settings.circle_reactive_power}_reactive_power"
    if settings.voltage_offset == "scaled_with_current":
        stem += (
            f"_terminal_offset_{settings.voltage_offset_at_full_output:g}V_full_output"
        )
    elif settings.voltage_offset == "constant":
        stem += f"_terminal_offset_{settings.voltage_offset_constant:g}V"
    if estimate_source is not None:
        stem += f"_estimate_{estimate_source}"
    return {
        "site_results": folder / f"{stem}_site_results.parquet",
        "site_days": folder / f"{stem}_site_days.parquet",
        "site_curtailment": folder / f"{stem}_site_curtailment.parquet",
        "settings": folder / f"{stem}_settings.json",
    }


def run_month(
    month: str,
    settings: JointSettings,
    sample: tuple[int, int] | None = None,
    chunks: int = 16,
    source: str = "local",
    save: bool = True,
    estimate_source: str | None = None,
    run_label: str | None = None,
    **loader_options,
) -> dict:
    """
    Assess every site of one AEST month, chunk by chunk.

    sample: (divisor, remainder) to run a reproducible subset (e.g. (8, 0) =
        one eighth of the sites); None = all sites.
    chunks: number of chunks the (sampled) sites are split into, to bound memory.
    estimate_source: None (no estimate) or the name of a cached estimate
        (estimate.DEFAULT_SOURCE = "stage1_ghi"; pull it first in notebook 04).
        Read chunk by chunk for the chunk's sites only.
    run_label: name for a run on a chosen site list (loader option
        site_ids=...). Required with site_ids when saving, so such a run is
        never saved under the whole-month name.
    Returns {"site_results", "site_days", "chunk_log"} (+ "site_curtailment"
    with an estimate) and, if save, writes them to table_paths(...).
    """
    if save and loader_options.get("site_ids") is not None and run_label is None:
        raise ValueError(
            "A run on a site list (site_ids=...) needs run_label=..., so it is not "
            "saved under the whole-month name."
        )
    if estimate_source is not None and not estimate.is_cached(month, estimate_source):
        raise FileNotFoundError(
            f"No cached estimate '{estimate_source}' for {month}: pull it first "
            "(notebook 04, section 1)."
        )
    divisor, remainder = sample if sample is not None else (1, 0)
    site_results, site_days, site_curtailments, chunk_log = [], [], [], []
    estimate_column = None
    for chunk in range(chunks):
        started = time.time()
        chunk_sample = (divisor * chunks, remainder + divisor * chunk)
        intervals = data.load_site_intervals(
            month, settings, source=source, site_sample=chunk_sample, **loader_options
        )
        if intervals.empty:
            chunk_log.append(
                {
                    "chunk": chunk,
                    "sites": 0,
                    "intervals": 0,
                    "seconds": round(time.time() - started, 1),
                }
            )
            continue
        coverage = None
        if estimate_source is not None:
            chunk_estimate = estimate.read_estimate(
                month, intervals["site_id"].unique(), estimate_source
            )
            intervals = intervals.merge(
                chunk_estimate, on=["site_id", "t_aest"], how="left"
            )
            estimate_column = "available_power_estimate"
            coverage = float(intervals[estimate_column].notna().mean())
        assessed = joint_state.assess_intervals(intervals, settings, estimate_column)
        site_results.append(summaries.site_results(assessed))
        day_table = summaries.site_day_table(assessed)
        if estimate_source is not None:
            site_curtailments.append(curtailment.site_curtailment(assessed, settings))
            day_table = day_table.merge(
                curtailment.site_day_curtailment(assessed, settings),
                on=["site_id", "day"],
                how="left",
            )
        site_days.append(day_table)
        chunk_log.append(
            {
                "chunk": chunk,
                "sites": int(intervals["site_id"].nunique()),
                "intervals": int(len(intervals)),
                "estimate_coverage": coverage,
                "seconds": round(time.time() - started, 1),
            }
        )
        del intervals, assessed
    output = {
        "site_results": pandas.concat(site_results, ignore_index=True)
        if site_results
        else pandas.DataFrame(),
        "site_days": pandas.concat(site_days, ignore_index=True)
        if site_days
        else pandas.DataFrame(),
        "chunk_log": pandas.DataFrame(chunk_log),
    }
    if estimate_source is not None:
        output["site_curtailment"] = (
            pandas.concat(site_curtailments, ignore_index=True)
            if site_curtailments
            else pandas.DataFrame()
        )
    if save:
        paths = table_paths(month, settings, sample, estimate_source, run_label)
        paths["site_results"].parent.mkdir(parents=True, exist_ok=True)
        output["site_results"].to_parquet(paths["site_results"], index=False)
        output["site_days"].to_parquet(paths["site_days"], index=False)
        if estimate_source is not None:
            output["site_curtailment"].to_parquet(
                paths["site_curtailment"], index=False
            )
        paths["settings"].write_text(
            json.dumps(
                {
                    "month": month,
                    "sample": sample,
                    "source": source,
                    "estimate_source": estimate_source,
                    "run_label": run_label,
                    **settings.describe(),
                },
                indent=2,
                default=str,
            )
        )
        output["paths"] = paths
    return output


def read_month(
    month: str,
    settings: JointSettings,
    sample: tuple[int, int] | None = None,
    estimate_source: str | None = None,
    run_label: str | None = None,
) -> dict:
    """
    Read the tables run_month saved (raises FileNotFoundError if that run has
    not been made: notebook 02, or notebook 04 with an estimate).
    """
    paths = table_paths(month, settings, sample, estimate_source, run_label)
    needed = [paths["site_results"], paths["site_days"]]
    if estimate_source is not None:
        needed.append(paths["site_curtailment"])
    for path in needed:
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} not found: run notebook 02 (or 04, with the estimate) "
                "with the same month, settings, sample and estimate."
            )
    tables = {
        "site_results": pandas.read_parquet(paths["site_results"]),
        "site_days": pandas.read_parquet(paths["site_days"]),
        "paths": paths,
    }
    if estimate_source is not None:
        tables["site_curtailment"] = pandas.read_parquet(paths["site_curtailment"])
    return tables


def pooled_site_results(
    months: list[str],
    settings: JointSettings,
    sample: tuple[int, int] | None = None,
    estimate_source: str | None = None,
    run_label: str | None = None,
) -> dict:
    """
    Read the saved site results of several months and combine them into one
    row per site (summaries.pool_site_results: counts added up, metrics and
    verdicts recomputed once, as Milestone #3 combined periods).
    Returns {"monthly": the months' site tables, "pooled": one row per site}.
    """
    monthly = pandas.concat(
        [
            read_month(month, settings, sample, estimate_source, run_label)[
                "site_results"
            ]
            for month in months
        ],
        ignore_index=True,
    )
    return {"monthly": monthly, "pooled": summaries.pool_site_results(monthly)}


def parity_with_category_counts(
    month: str, settings: JointSettings, sample=(64, 0)
) -> pandas.DataFrame:
    """
    Volt-VAr parity check: our zone x category counts against
    standard_plots.lib.sources.category_counts (the earlier Jan 2025 runs) for
    the same sites. Returns one row per count column with the totals and the
    number of sites that differ (all zeros = identical).
    """
    from shared.vvar_metrics import count_columns

    from standard_plots.lib import sources

    intervals = data.local_site_intervals(month, settings, site_sample=sample)
    assessed = joint_state.assess_intervals(intervals, settings)
    ours = summaries.volt_var_site_results(assessed).set_index("site_id")
    sites = sorted(ours.index)
    theirs = sources.category_counts(
        month,
        site_ids=sites,
        tol=settings.reactive_power_tolerance,
        p_tol=settings.active_power_tolerance,
        p_tol_vvar=settings.active_power_tolerance,
        v_tol=settings.voltage_tolerance,
        zone_rule=settings.volt_var_zone_rule,
        with_metadata=False,
    ).set_index("site_id")
    columns = ["n_valid", "n_A", "n_B", "n_C", "n_D", "n_days_A"] + count_columns()
    rows = []
    for column in columns:
        difference = ours.loc[sites, column] - theirs.loc[sites, column]
        rows.append(
            {
                "count": column,
                "ours_total": int(ours.loc[sites, column].sum()),
                "category_counts_total": int(theirs.loc[sites, column].sum()),
                "sites_differing": int((difference != 0).sum()),
            }
        )
    table = pandas.DataFrame(rows)
    table.attrs["sites_compared"] = len(sites)
    return table
