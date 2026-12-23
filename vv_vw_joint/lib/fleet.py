"""
Fleet scale-up: the pvlib estimate for every site and month (notebook 08) and
the two-year assessment with both estimates (notebook 09).
==============================================================================

Same method as the pilot (notebooks 05-07); this module only makes it run at
fleet size, in pieces that are saved as they finish, so a run that stops
(crash, restart, closed laptop) picks up where it left off:

    step                        piece saved (outside the repository)          resumes at
    fleet sites and chunks      cache/fleet_<tag>/sites.parquet               (fixed once made)
    fit observations            .../observations/chunk_<k>/<month>.parquet    chunk x month
    orientation fits            .../fits/chunk_<k>_sites.parquet (+ seasons)  chunk
    estimate, staged            .../estimates/<month>/chunk_<k>.parquet       month x chunk
                                (+ site-gate statistics next to it)
    estimate, registered        cache/estimate_pvlib_bom[_raw]_<month>.parquet month
    assessment (notebook 09)    tables/02_<month>_..._estimate_<source>_*     month x estimate

A piece is written to a temporary name and renamed when complete, so a half-
written file never counts as done. Delete a piece to redo it.

Sites are split into fixed chunks (sites.parquet), so every step processes a
bounded number of sites at a time and the split stays the same across
resumes.

New data (a new year): run the same notebooks with the longer month list and
extend=True. New sites get new chunks (existing chunks never change), so
every saved piece stays valid and only the new pieces are computed: fit
observations for the new months and new chunks, fits for the new chunks
(existing sites keep their fits: the panel orientation does not change;
refit=True refits chunks whose fit months changed), estimates for the new
months and new chunks, then the gate is pooled again over all months and
every month is registered again (minutes). gate_changes() lists the sites
whose gate verdict changed, i.e. whose earlier months would assess slightly
differently.

The site quality gate (filter 1) is computed ONCE over all estimate months
(pooled MAPE per site), as the pilot's caveat said it should be: the
estimate is staged per month with filters 3a and 3b, with each site's MAPE
sums next to it; the gate is pooled after the last month; then each month is
registered with the gate applied and floored at measured P.
"""

from __future__ import annotations

import json
import time

import numpy
import pandas

from vv_vw_joint.lib import _paths, orientation, pvlib_estimate

#: Default tag of the fleet run (names its folder and its fits).
FLEET_TAG = "2024_2025"


# ---------------------------------------------------------------------------
# 0. Folders and small helpers
# ---------------------------------------------------------------------------
def folder(tag: str = FLEET_TAG, *parts):
    """cache/fleet_<tag>/<parts...> (outside the repository)."""
    path = _paths.output_directory("cache") / f"fleet_{tag}"
    for part in parts:
        path = path / str(part)
    return path


def _write_parquet(frame: pandas.DataFrame, path) -> None:
    """Write to a temporary name, then rename: a half-written file never counts as done."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def _say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------------------
# 1. Fleet sites and chunks
# ---------------------------------------------------------------------------
def fleet_sites(
    months,
    joint_settings,
    tag: str = FLEET_TAG,
    chunk_size: int = 1000,
    limit_to=None,
    extend: bool = False,
) -> pandas.DataFrame:
    """
    Every site with PV circuits in any of the months (the local store's sites,
    after the export-limit exclusion and with 1 or 3 PV circuits, as in every
    month run), split into fixed chunks of `chunk_size`. Made once and saved;
    later calls read it back (delete sites.parquet to redo it). limit_to: a
    site list to keep (for a test run on a few sites).

    extend=True: months not in the saved run are read too, and sites not yet
    in the table are added as NEW chunks (numbered after the last), so the
    existing chunks, and every piece saved for them, stay as they are.
    """
    from vv_vw_joint.lib import data

    path = folder(tag, "sites.parquet")
    if path.exists() and not extend:
        return pandas.read_parquet(path)
    if path.exists():
        return _extend_sites(tag, months, joint_settings, chunk_size, limit_to)
    found = set()
    for month in months:
        found |= set(int(site) for site in data.local_site_list(month, joint_settings))
        _say(f"sites: {month} read, {len(found):,} so far")
    if limit_to is not None:
        found &= set(int(site) for site in limit_to)
    sites = pandas.DataFrame({"site_id": sorted(found)})
    sites["chunk"] = numpy.arange(len(sites)) // int(chunk_size)
    _write_parquet(sites, path)
    (folder(tag) / "run.json").write_text(
        json.dumps(
            {
                "months": list(months),
                "chunk_size": int(chunk_size),
                **joint_settings.describe(),
            },
            indent=2,
            default=str,
        )
    )
    return sites


def run_description(tag: str = FLEET_TAG) -> dict:
    """The saved run.json (months, chunk size, settings, extensions)."""
    path = folder(tag) / "run.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _extend_sites(
    tag, months, joint_settings, chunk_size, limit_to
) -> pandas.DataFrame:
    from vv_vw_joint.lib import data

    path = folder(tag, "sites.parquet")
    sites = pandas.read_parquet(path)
    description = run_description(tag)
    known_months = list(description.get("months", []))
    new_months = [month for month in months if month not in known_months]
    if not new_months:
        _say("sites: no new months; the site table is unchanged")
        return sites
    found = set()
    for month in new_months:
        found |= set(int(site) for site in data.local_site_list(month, joint_settings))
        _say(f"sites: {month} read (new month)")
    if limit_to is not None:
        found &= set(int(site) for site in limit_to)
    new_sites = sorted(found - set(sites["site_id"].astype(int)))
    size = int(description.get("chunk_size", chunk_size))
    if new_sites:
        first = int(sites["chunk"].max()) + 1
        added = pandas.DataFrame({"site_id": new_sites})
        added["chunk"] = first + numpy.arange(len(added)) // size
        sites = pandas.concat([sites, added], ignore_index=True)
        _write_parquet(sites, path)
    description["months"] = known_months + new_months
    description.setdefault("extensions", []).append(
        {
            "added_months": new_months,
            "added_sites": len(new_sites),
            "added_chunks": sorted(set(added["chunk"].astype(int)))
            if new_sites
            else [],
            "date": time.strftime("%Y-%m-%d"),
        }
    )
    (folder(tag) / "run.json").write_text(
        json.dumps(description, indent=2, default=str)
    )
    _say(
        f"sites: {len(new_months)} new months, {len(new_sites):,} new sites "
        f"({sites['chunk'].nunique()} chunks in all)"
    )
    return sites


def chunk_sites(sites: pandas.DataFrame, chunk: int) -> list[int]:
    return sites.loc[sites["chunk"] == chunk, "site_id"].astype(int).tolist()


def chunks(sites: pandas.DataFrame) -> list[int]:
    return sorted(int(chunk) for chunk in sites["chunk"].unique())


# ---------------------------------------------------------------------------
# 2. Fit observations, per chunk and month
# ---------------------------------------------------------------------------
OBSERVATION_COLUMNS = ["site_id", "t_aest", "day", "active_power", "rating", "hour"]


def observations_path(tag: str, chunk: int, month: str):
    return folder(tag, "observations", f"chunk_{chunk:03d}", f"{month}.parquet")


def collect_observations(
    tag: str,
    sites: pandas.DataFrame,
    months,
    joint_settings,
    fit_settings: orientation.FitSettings = orientation.PAPER,
) -> pandas.DataFrame:
    """
    Fit observations for every chunk and month not yet saved (an empty file
    is saved for a month with none, so it is not redone). Returns a log.
    """
    from vv_vw_joint.lib import irradiance

    log = []
    for chunk in chunks(sites):
        pending = [m for m in months if not observations_path(tag, chunk, m).exists()]
        if not pending:
            continue
        grid = irradiance.site_grid_points(chunk_sites(sites, chunk))
        for month in pending:
            started = time.time()
            found = orientation.collect_observations(
                [month], grid, joint_settings, fit_settings
            )
            found = found.reindex(columns=OBSERVATION_COLUMNS)
            _write_parquet(found, observations_path(tag, chunk, month))
            seconds = round(time.time() - started, 1)
            log.append(
                {
                    "chunk": chunk,
                    "month": month,
                    "observations": len(found),
                    "seconds": seconds,
                }
            )
            _say(f"observations: chunk {chunk}, {month}: {len(found):,} in {seconds} s")
    return pandas.DataFrame(log)


def read_observations(tag: str, chunk: int) -> pandas.DataFrame:
    """All saved months of one chunk."""
    paths = sorted(folder(tag, "observations", f"chunk_{chunk:03d}").glob("*.parquet"))
    frames = [pandas.read_parquet(path) for path in paths]
    frames = [frame for frame in frames if len(frame)]
    if not frames:
        return pandas.DataFrame(columns=OBSERVATION_COLUMNS)
    return pandas.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 3. Orientation fits, per chunk (parallel)
# ---------------------------------------------------------------------------
def fits_path(tag: str, chunk: int, kind: str = "sites"):
    return folder(tag, "fits", f"chunk_{chunk:03d}_{kind}.parquet")


def fit_chunk(
    tag: str,
    chunk: int,
    site_ids: list[int],
    fit_settings: orientation.FitSettings,
    cross_check: bool,
) -> tuple[int, int, float]:
    """Fit one chunk and save it (module level, so worker processes can run it)."""
    from vv_vw_joint.lib import irradiance

    started = time.time()
    grid = irradiance.site_grid_points(site_ids)
    observations = read_observations(tag, chunk)
    fitted = orientation.fit_sites(
        grid, observations, fit_settings, cross_check=cross_check
    )
    _write_parquet(fitted["seasons"], fits_path(tag, chunk, "seasons"))
    _write_parquet(fitted["sites"], fits_path(tag, chunk, "sites"))
    fits_months_path(tag, chunk).write_text(json.dumps(observation_months(tag, chunk)))
    return chunk, len(fitted["sites"]), round(time.time() - started, 1)


def observation_months(tag: str, chunk: int) -> list[str]:
    """The months with saved fit observations for a chunk."""
    paths = folder(tag, "observations", f"chunk_{chunk:03d}").glob("*.parquet")
    return sorted(path.stem for path in paths)


def fits_months_path(tag: str, chunk: int):
    return folder(tag, "fits", f"chunk_{chunk:03d}_months.json")


def fitted_months(tag: str, chunk: int) -> list[str] | None:
    """The observation months a chunk was fitted on (None if not recorded)."""
    path = fits_months_path(tag, chunk)
    return json.loads(path.read_text()) if path.exists() else None


def _forget_chunk_estimates(tag: str, chunk: int) -> int:
    """Delete a chunk's staged estimates (all months), so they are staged again."""
    removed = 0
    for path in folder(tag, "estimates").glob(f"*/chunk_{chunk:03d}_*.parquet"):
        path.unlink()
        removed += 1
    return removed


def fit_fleet(
    tag: str,
    sites: pandas.DataFrame,
    fit_settings: orientation.FitSettings = orientation.PAPER,
    cross_check: bool = True,
    workers: int = 1,
    refit: bool = False,
) -> pandas.DataFrame:
    """
    Fit every chunk not yet saved, `workers` chunks at a time (separate
    processes), then combine all chunks into the fleet fit tables
    (orientation.results_paths(tag)). Returns the fleet site table.

    refit=True also refits chunks whose saved fit used different observation
    months than are saved now (e.g. after adding a year), and deletes their
    staged estimates so those are staged again with the new fits. Default
    False: a fitted site keeps its fit.
    """
    if refit:
        for chunk in chunks(sites):
            if fits_path(tag, chunk).exists() and fitted_months(tag, chunk) != (
                observation_months(tag, chunk)
            ):
                fits_path(tag, chunk).unlink()
                removed = _forget_chunk_estimates(tag, chunk)
                _say(
                    f"fits: chunk {chunk} will be refitted ({removed} staged files removed)"
                )
    pending = [chunk for chunk in chunks(sites) if not fits_path(tag, chunk).exists()]
    _say(
        f"fits: {len(pending)} of {len(chunks(sites))} chunks to fit, {workers} at a time"
    )
    arguments = [
        (tag, chunk, chunk_sites(sites, chunk), fit_settings, cross_check)
        for chunk in pending
    ]
    if workers > 1 and len(arguments) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fit_chunk, *argument) for argument in arguments]
            for future in as_completed(futures):
                chunk, count, seconds = future.result()
                _say(f"fits: chunk {chunk} done ({count} sites, {seconds} s)")
    else:
        for argument in arguments:
            chunk, count, seconds = fit_chunk(*argument)
            _say(f"fits: chunk {chunk} done ({count} sites, {seconds} s)")
    return combine_fits(tag, sites)


def combine_fits(tag: str, sites: pandas.DataFrame) -> pandas.DataFrame:
    """Join the chunk fit tables into orientation.results_paths(tag) and return the sites."""
    missing = [chunk for chunk in chunks(sites) if not fits_path(tag, chunk).exists()]
    if missing:
        raise FileNotFoundError(f"Chunks not fitted yet: {missing}")
    site_table = pandas.concat(
        [pandas.read_parquet(fits_path(tag, chunk)) for chunk in chunks(sites)],
        ignore_index=True,
    )
    seasons = [
        pandas.read_parquet(fits_path(tag, chunk, "seasons"))
        for chunk in chunks(sites)
        if fits_path(tag, chunk, "seasons").exists()
    ]
    seasons = [frame for frame in seasons if len(frame)]
    paths = orientation.results_paths(tag)
    _write_parquet(site_table, paths["sites"])
    _write_parquet(
        pandas.concat(seasons, ignore_index=True) if seasons else pandas.DataFrame(),
        paths["seasons"],
    )
    return site_table


# ---------------------------------------------------------------------------
# 4. Estimates: staged per month and chunk, gate pooled, then registered
# ---------------------------------------------------------------------------
STAGED_COLUMNS = ["site_id", "t_aest", "available_power_estimate", "measured_power"]


def staged_path(tag: str, month: str, chunk: int, kind: str = "rows"):
    return folder(tag, "estimates", month, f"chunk_{chunk:03d}_{kind}.parquet")


def _without_gate(filters: pvlib_estimate.EstimateFilters):
    return filters.with_changes(site_mape_maximum=None)


def stage_month_chunk(
    tag: str,
    month: str,
    chunk: int,
    chunk_fits: pandas.DataFrame,
    joint_settings,
    filters: pvlib_estimate.EstimateFilters = pvlib_estimate.HEADLINE,
    method: str = "repeat",
    albedo: float = orientation.PAPER.albedo,
) -> int:
    """
    One month for one chunk: the estimate with filters 3a and 3b (no gate yet),
    measured P where valid (for the floor later), and each site's MAPE sums
    for the pooled gate. Returns the number of rows staged.
    """
    from vv_vw_joint.lib import data, irradiance

    grid = irradiance.site_grid_points(chunk_fits["site_id"].tolist())
    detail = pvlib_estimate.month_estimate(month, chunk_fits, grid, method, albedo)
    if detail.empty:
        rows = pandas.DataFrame(columns=STAGED_COLUMNS)
        gate = pandas.DataFrame(
            columns=["site_id", "relative_error_sum", "mape_intervals"]
        )
    else:
        intervals = data.local_site_intervals(
            month, joint_settings, site_ids=sorted(detail["site_id"].unique())
        )
        joined = pvlib_estimate._with_measurements(detail, intervals)
        keep = pvlib_estimate._sun_and_sky(joined, filters)
        measured = joined["active_power"].where(joined["all_circuits_present"].eq(True))
        rows = joined.loc[
            keep, ["site_id", "t_aest", "available_power_estimate"]
        ].assign(measured_power=measured[keep].to_numpy())
        population = (
            keep
            & pvlib_estimate.unconstrained(joined)
            & (
                joined["active_power"]
                >= filters.mape_minimum_measured_share * joined["rating"]
            )
        )
        judged = joined.loc[population]
        relative = (
            judged["available_power_estimate"] - judged["active_power"]
        ).abs() / judged["active_power"]
        gate = (
            judged.assign(relative_error=relative)
            .groupby("site_id")
            .agg(
                relative_error_sum=("relative_error", "sum"),
                mape_intervals=("relative_error", "size"),
            )
            .reset_index()
        )
    _write_parquet(gate, staged_path(tag, month, chunk, "gate"))
    _write_parquet(rows.reindex(columns=STAGED_COLUMNS), staged_path(tag, month, chunk))
    return len(rows)


def stage_estimates(
    tag: str,
    sites: pandas.DataFrame,
    fits: pandas.DataFrame,
    months,
    joint_settings,
    filters: pvlib_estimate.EstimateFilters = pvlib_estimate.HEADLINE,
    method: str = "repeat",
    albedo: float = orientation.PAPER.albedo,
) -> pandas.DataFrame:
    """Stage every month x chunk not yet staged (resumable). Returns a log."""
    fitted = fits.loc[fits["fit_status"] == "fitted"]
    log = []
    for month in months:
        for chunk in chunks(sites):
            if staged_path(tag, month, chunk).exists():
                continue
            started = time.time()
            chunk_fits = fitted.loc[fitted["site_id"].isin(chunk_sites(sites, chunk))]
            count = stage_month_chunk(
                tag, month, chunk, chunk_fits, joint_settings, filters, method, albedo
            )
            seconds = round(time.time() - started, 1)
            log.append(
                {"month": month, "chunk": chunk, "rows": count, "seconds": seconds}
            )
            _say(f"estimate: {month}, chunk {chunk}: {count:,} rows in {seconds} s")
    return pandas.DataFrame(log)


def pooled_gate(
    tag: str,
    sites: pandas.DataFrame,
    months,
    filters: pvlib_estimate.EstimateFilters = pvlib_estimate.HEADLINE,
) -> pandas.DataFrame:
    """
    Filter 1 over all the months: each site's MAPE from its summed relative
    errors and interval counts; it passes below the maximum with at least the
    minimum number of intervals (same rule as the monthly gate, on more data).
    """
    parts = [
        pandas.read_parquet(staged_path(tag, month, chunk, "gate"))
        for month in months
        for chunk in chunks(sites)
        if staged_path(tag, month, chunk, "gate").exists()
    ]
    parts = [part for part in parts if len(part)]
    if not parts:
        return pandas.DataFrame(
            columns=[
                "site_id",
                "mape_intervals",
                "mape_percent",
                "passes_gate",
                "gate_reason",
            ]
        )
    summed = (
        pandas.concat(parts)
        .groupby("site_id")[["relative_error_sum", "mape_intervals"]]
        .sum()
    )
    gate = pandas.DataFrame(
        {
            "mape_intervals": summed["mape_intervals"].astype(int),
            "mape_percent": 100
            * summed["relative_error_sum"]
            / summed["mape_intervals"].where(summed["mape_intervals"] > 0),
        }
    )
    enough = gate["mape_intervals"] >= filters.mape_minimum_intervals
    if filters.site_mape_maximum is None:
        passes = pandas.Series(True, index=gate.index)
    else:
        passes = enough & (gate["mape_percent"] < filters.site_mape_maximum)
    gate["passes_gate"] = passes
    gate["gate_reason"] = numpy.select(
        [
            (filters.site_mape_maximum is not None) & ~enough.to_numpy(),
            ~passes.to_numpy(),
        ],
        ["too few intervals for the MAPE", "MAPE above the maximum"],
        default="passes",
    )
    return gate.reset_index()


def gate_changes(tag: str, gate: pandas.DataFrame) -> pandas.DataFrame:
    """
    Compare the gate with the one saved by the previous call (gate.parquet),
    then save this one. Returns the sites whose verdict changed: their earlier
    months were assessed with the old verdict (re-assess those months to
    update them, or report the count). Empty the first time.
    """
    path = folder(tag, "gate.parquet")
    current = gate[["site_id", "passes_gate"]].copy()
    if path.exists():
        previous = pandas.read_parquet(path)[["site_id", "passes_gate"]]
        merged = previous.merge(
            current, on="site_id", how="outer", suffixes=("_before", "_now")
        )
        changed = merged.loc[
            merged["passes_gate_before"].astype("boolean").fillna(False)
            != merged["passes_gate_now"].astype("boolean").fillna(False)
        ]
    else:
        changed = pandas.DataFrame(
            columns=["site_id", "passes_gate_before", "passes_gate_now"]
        )
    _write_parquet(gate, path)
    return changed.reset_index(drop=True)


def register_estimates(
    tag: str,
    sites: pandas.DataFrame,
    months,
    gate: pandas.DataFrame,
    source: str = pvlib_estimate.SOURCE,
) -> pandas.DataFrame:
    """
    For each month: the staged rows of the sites passing the pooled gate,
    registered as `<source>_raw` and, floored at measured P, as `<source>`
    (every fleet site's rows are replaced). Returns a summary per month.
    """
    passing = set(gate.loc[gate["passes_gate"], "site_id"].astype(int))
    fleet = set(sites["site_id"].astype(int))
    summary = []
    for month in months:
        parts = [
            pandas.read_parquet(staged_path(tag, month, chunk))
            for chunk in chunks(sites)
            if staged_path(tag, month, chunk).exists()
        ]
        parts = [part for part in parts if len(part)]
        if not parts:
            summary.append({"month": month, "sites": 0, "intervals": 0})
            continue
        rows = pandas.concat(parts, ignore_index=True)
        rows = rows.loc[rows["site_id"].isin(passing)]
        raw = rows[["site_id", "t_aest", "available_power_estimate"]]
        floored = raw.assign(
            available_power_estimate=numpy.fmax(
                rows["available_power_estimate"].to_numpy(),
                rows["measured_power"].to_numpy(dtype=float),
            )
        )
        pvlib_estimate.register(month, raw, f"{source}_raw", replace_sites=fleet)
        pvlib_estimate.register(month, floored, source, replace_sites=fleet)
        summary.append(
            {
                "month": month,
                "sites": int(raw["site_id"].nunique()),
                "intervals": len(raw),
            }
        )
        _say(f"registered: {month}, {summary[-1]['sites']:,} sites")
    return pandas.DataFrame(summary)


# ---------------------------------------------------------------------------
# 5. Two-year assessment (notebook 09): month x estimate, resumable
# ---------------------------------------------------------------------------
def assess_months(
    months,
    joint_settings,
    sources,
    chunks_per_month: int = 32,
    rerun: bool = False,
    sample: tuple[int, int] | None = None,
) -> pandas.DataFrame:
    """
    pipeline.run_month for every month and estimate whose tables are not yet
    saved (whole fleet: sample None; a sample for a test run). A month
    interrupted halfway is redone whole. Returns a log of what ran and what was already there.
    """
    from vv_vw_joint.lib import estimate, pipeline

    log = []
    for month in months:
        for source in sources:
            paths = pipeline.table_paths(month, joint_settings, sample, source)
            if not rerun and all(
                paths[name].exists()
                for name in ("site_results", "site_days", "site_curtailment")
            ):
                log.append(
                    {"month": month, "estimate": source, "status": "already saved"}
                )
                continue
            if not estimate.is_cached(month, source):
                log.append(
                    {"month": month, "estimate": source, "status": "estimate missing"}
                )
                _say(f"assessment: {month}, {source}: estimate not cached, skipped")
                continue
            started = time.time()
            pipeline.run_month(
                month,
                joint_settings,
                sample=sample,
                chunks=chunks_per_month,
                estimate_source=source,
            )
            minutes = round((time.time() - started) / 60, 1)
            log.append(
                {
                    "month": month,
                    "estimate": source,
                    "status": "ran",
                    "minutes": minutes,
                }
            )
            _say(f"assessment: {month}, {source}: done in {minutes} min")
    return pandas.DataFrame(log)


def pooled_runs(months, joint_settings, sources, sample=None) -> dict:
    """
    {source: {"site_results": one row per site over all months (counts added
    up, verdicts recomputed), "site_curtailment": the months' curtailment
    tables stacked (the energy balance sums them)}} for the comparison tables
    (estimate_comparison works on these as on one month).
    """
    from vv_vw_joint.lib import pipeline

    runs = {}
    for source in sources:
        pooled = pipeline.pooled_site_results(months, joint_settings, sample, source)
        curtailment_tables = [
            pipeline.read_month(month, joint_settings, sample, source)[
                "site_curtailment"
            ]
            for month in months
        ]
        runs[source] = {
            "site_results": pooled["pooled"],
            "site_curtailment": pandas.concat(curtailment_tables, ignore_index=True),
        }
    return runs


def pooled_paths(period: str, source: str) -> dict:
    """Where save_pooled keeps one period's pooled tables (read by notebook 10)."""
    folder_path = _paths.output_directory("tables")
    stem = f"09_pooled_{period}_{source}"
    return {
        "site_results": folder_path / f"{stem}_site_results.parquet",
        "site_curtailment": folder_path / f"{stem}_site_curtailment.parquet",
    }


def save_pooled(period: str, runs: dict) -> None:
    """
    Save pooled_runs' output for one period: the pooled site results, and the
    curtailment summed per site over the period's months (energies and
    interval counts add up).
    """
    for source, tables in runs.items():
        paths = pooled_paths(period, source)
        paths["site_results"].parent.mkdir(parents=True, exist_ok=True)
        _write_parquet(tables["site_results"], paths["site_results"])
        curtailment = tables["site_curtailment"]
        numeric = [
            column
            for column in curtailment.select_dtypes("number").columns
            if column != "site_id"
        ]
        per_site = curtailment.groupby("site_id")[numeric].sum()
        # months with data per site, for annualised (per-year) figures
        per_site["months_with_data"] = curtailment.groupby("site_id").size()
        per_site = per_site.reset_index()
        _write_parquet(per_site, paths["site_curtailment"])


def read_pooled(period: str, source: str) -> dict:
    """The tables save_pooled wrote for one period and estimate."""
    return {
        name: pandas.read_parquet(path)
        for name, path in pooled_paths(period, source).items()
    }


# ---------------------------------------------------------------------------
# 6. Stage 1 estimate for every month (notebook 09; Athena, asked first)
# ---------------------------------------------------------------------------
def stage1_size_check(months) -> pandas.DataFrame:
    """FREE: estimate.estimate_scan_preview for every month not yet cached (its total row)."""
    from vv_vw_joint.lib import estimate

    rows = []
    for month in months:
        if estimate.is_cached(month):
            rows.append({"month": month, "status": "cached"})
            continue
        preview = estimate.estimate_scan_preview(month)
        total = preview.loc[preview["partition"] == "total"].iloc[0].to_dict()
        rows.append({"month": month, "status": "to pull", **total})
        _say(f"Stage 1 size check: {month}")
    table = pandas.DataFrame(rows).drop(columns="partition", errors="ignore")
    return table


def pull_stage1(months, joint_settings, allow_athena: bool = False) -> pandas.DataFrame:
    """
    estimate.pull_estimate for every month not yet cached, for all the local
    store's sites of the month (export-limited sites included, so the cache
    serves every setting, as notebook 04 does). Costs money: refuses unless
    allow_athena=True. Resumable: cached months are skipped.
    """
    from vv_vw_joint.lib import data, estimate

    every_site = joint_settings.with_changes(exclude_export_limited_sites="none")
    log = []
    for month in months:
        if estimate.is_cached(month):
            log.append({"month": month, "status": "cached"})
            continue
        if not allow_athena:
            raise PermissionError(
                "pull_stage1 runs Athena queries (costs money). Check stage1_size_check(months), "
                "then call again with allow_athena=True."
            )
        started = time.time()
        sites = data.local_site_list(month, every_site)
        estimate.pull_estimate(month, site_ids=sites, allow_athena=True)
        minutes = round((time.time() - started) / 60, 1)
        log.append(
            {
                "month": month,
                "status": "pulled",
                "sites": len(sites),
                "minutes": minutes,
            }
        )
        _say(f"Stage 1: {month} pulled ({len(sites):,} sites, {minutes} min)")
    return pandas.DataFrame(log)
