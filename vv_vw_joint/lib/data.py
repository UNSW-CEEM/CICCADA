"""
Site-interval data for the joint analysis.
==============================================================================

Every source produces the same table, one row per site and 5-minute interval:

    site_id                 site identifier
    t_aest                  interval timestamp, AEST (fixed UTC+10, no daylight saving)
    day                     AEST date, 'YYYY-MM-DD'
    month                   AEST month, 'YYYY-MM'
    voltage                 mean voltage of the site's PV circuits (V); the
                            AS/NZS 4777.2 Cl. 3.3.2.1 reference for 3-phase sites
    active_power            sum of the PV circuits' active power (kW), generation positive
    reactive_power          sum of the PV circuits' reactive power (kvar),
                            generator convention (+ supplying, - absorbing)
    rating                  the rating chosen in settings.rating_basis (kW):
                            ac_capacity_kw (default) or s_99
    number_of_pv_circuits   PV circuits seen for the site in the month (1 or 3)
    cohort                  '1P' (one PV circuit) or '3P' (three)
    all_circuits_present    every PV circuit reported a usable reading
                            (0 < V < 300 V, P and Q present); otherwise the
                            interval is invalid (scored as missing)

Sources
-------
"local": the local Solar Analytics store (%LOCALAPPDATA%/ciccada/ami_store).
    Table `ami_raw_phaseseparate`, rows with circuit_type = 'pv_site_net'.
    These are real measured circuits: raw `ts` rows (landed from Athena by
    bms_sa_review/synthetic_ami_creation) with circuit polarity applied
    (P_kw_signed, Q_kvar_signed). Only `ami_meter` in that store is synthetic.
    The store holds a SUBSET of the fleet: sites whose circuits passed the
    AMI circuit selection (which also needs a usable load circuit).
    Site totals are built exactly as standard_plots/lib/sources.category_counts
    builds them (the earlier Jan 2025 conformance runs), so results can be
    compared one to one:
        voltage        = mean of the PV circuits' V (usable circuits only)
        active_power   = sum of P_kw_signed
        reactive_power = sum of Q_kvar_signed
        valid          = every PV circuit of the site (counted over the whole
                         AEST month) is usable in the interval
    Months are AEST, so one month reads two UTC partitions.

"aws": Athena, solar_analytics_iceberg (`ts` joined to `meta_up23c`), with the
    same arithmetic the Stage 2 builders and standard_plots use:
        P = sum(power x circuit_polarity) / 1000
        Q = sum(energy_reactive x circuit_polarity) / 1000 x 12   (5-min energy -> power)
        V = mean voltage of the PV circuits
    NOT RUN YET. It only builds the SQL; running it needs allow_athena=True
    and a parity check against the local store on one month (phase 5).

Site exclusion (settings.exclude_export_limited_sites), from the site metadata:
    "both" (default): drop sites with flex_export_detected OR export_limit_kw > 0
    "flex_export_detected" / "export_limit_kw": drop only that group
    "none": keep every site
"""

from __future__ import annotations

import pandas

from standard_plots.lib import sources
from vv_vw_joint.lib import _paths  # noqa: F401  (puts the repository root on sys.path)
from vv_vw_joint.lib.settings import JointSettings

#: PV circuit counts kept, per cohort (as category_counts).
COHORT_CIRCUITS = {"1P": (1,), "3P": (3,), None: (1, 3)}

#: Usable voltage range for a circuit reading (open interval), as the shared rules.
_VOLTAGE_RANGE = (0.0, 300.0)

SITE_INTERVAL_COLUMNS = [
    "site_id",
    "t_aest",
    "day",
    "month",
    "voltage",
    "active_power",
    "reactive_power",
    "rating",
    "number_of_pv_circuits",
    "cohort",
    "all_circuits_present",
]


# ---------------------------------------------------------------------------
# 1. Site metadata and exclusions
# ---------------------------------------------------------------------------
def local_store_directory():
    """The local Solar Analytics store (same resolution as standard_plots)."""
    return sources.local_store_dir()


def site_metadata() -> pandas.DataFrame:
    """One row per site from the local store's ami_site_metadata.parquet."""
    import duckdb

    path = (local_store_directory() / "ami_site_metadata.parquet").as_posix()
    connection = duckdb.connect()
    try:
        metadata = connection.execute(f"SELECT * FROM read_parquet('{path}')").df()
    finally:
        connection.close()
    return metadata.drop_duplicates("site_id").reset_index(drop=True)


def export_limited_sites(
    metadata: pandas.DataFrame, settings: JointSettings
) -> pandas.Series:
    """
    Boolean per metadata row: the site is excluded by
    settings.exclude_export_limited_sites.
    """
    flex = metadata["flex_export_detected"].fillna(False).astype(bool)
    declared_limit = metadata["export_limit_kw"].fillna(0.0) > 0
    choice = settings.exclude_export_limited_sites
    if choice == "both":
        return flex | declared_limit
    if choice == "flex_export_detected":
        return flex
    if choice == "export_limit_kw":
        return declared_limit
    return pandas.Series(False, index=metadata.index)


def exclusion_summary(metadata: pandas.DataFrame) -> pandas.DataFrame:
    """How many sites each exclusion choice removes (for notebook headers)."""
    from vv_vw_joint.lib.settings import EXPORT_LIMIT_EXCLUSION_OPTIONS, SOLAR_ANALYTICS

    rows = []
    for choice in EXPORT_LIMIT_EXCLUSION_OPTIONS:
        excluded = export_limited_sites(
            metadata, SOLAR_ANALYTICS.with_changes(exclude_export_limited_sites=choice)
        )
        rows.append(
            {
                "exclude_export_limited_sites": choice,
                "sites_excluded": int(excluded.sum()),
                "sites_kept": int((~excluded).sum()),
            }
        )
    return pandas.DataFrame(rows)


def _rating_column(settings: JointSettings) -> str:
    return {"ac_capacity_kw": "ac_capacity_kw", "s_99": "s_99"}[settings.rating_basis]


# ---------------------------------------------------------------------------
# 2. Local store
# ---------------------------------------------------------------------------
def _site_filter_sql(site_ids=None, site_sample=None) -> str:
    """SQL predicate for a site list or a deterministic sample (site_id % divisor = remainder)."""
    clauses = []
    if site_ids is not None:
        identifiers = ", ".join(str(int(site)) for site in site_ids)
        clauses.append(f"site_id IN ({identifiers})" if identifiers else "FALSE")
    if site_sample is not None:
        divisor, remainder = site_sample
        clauses.append(f"site_id % {int(divisor)} = {int(remainder)}")
    return ("AND " + " AND ".join(clauses)) if clauses else ""


def local_site_intervals(
    month: str,
    settings: JointSettings,
    site_ids=None,
    site_sample: tuple[int, int] | None = None,
    day: str | None = None,
    cohort: str | None = None,
    memory_limit: str = "4GB",
    threads: int = 4,
) -> pandas.DataFrame:
    """
    Site-interval table (SITE_INTERVAL_COLUMNS) for one AEST month from the
    local store.

    month: 'YYYY-MM' (AEST).
    site_ids / site_sample: restrict the sites (a list, or (divisor, remainder)
        for a reproducible sample, e.g. (8, 0) = one eighth of the sites).
    day: 'YYYY-MM-DD' to return one AEST day only. PV circuits are still
        counted over the whole month, as in the month runs.
    cohort: '1P', '3P' or None (both).
    Export-limited sites are dropped as settings.exclude_export_limited_sites says.
    """
    import duckdb

    store = local_store_directory()
    files, utc_start, utc_end = sources._month_scan(store, month)
    low_voltage, high_voltage = _VOLTAGE_RANGE
    circuits_kept = ", ".join(str(count) for count in COHORT_CIRCUITS[cohort])
    site_filter = _site_filter_sql(site_ids, site_sample)
    day_filter = ""
    if day is not None:
        day_start = pandas.Timestamp(day).normalize()
        day_end = day_start + pandas.Timedelta(days=1)
        day_filter = f"WHERE s.t_aest >= TIMESTAMP '{day_start}' AND s.t_aest < TIMESTAMP '{day_end}'"

    sql = f"""
    WITH pv AS (
        SELECT site_id, circuit_id, t_stamp + INTERVAL 10 HOUR AS t_aest, V,
               P_kw_signed AS P, Q_kvar_signed AS Q,
               (V > {low_voltage} AND V < {high_voltage}
                AND P_kw_signed IS NOT NULL AND Q_kvar_signed IS NOT NULL) AS circuit_usable
        FROM read_parquet({files})
        WHERE circuit_type = 'pv_site_net'
          AND t_stamp >= TIMESTAMP '{utc_start}' AND t_stamp < TIMESTAMP '{utc_end}'
          {site_filter}
    ),
    circuits AS (
        SELECT site_id, count(DISTINCT circuit_id) AS number_of_pv_circuits FROM pv GROUP BY 1
    ),
    site_totals AS (
        SELECT site_id, t_aest,
               avg(V) FILTER (WHERE circuit_usable) AS voltage,
               sum(P) FILTER (WHERE circuit_usable) AS active_power,
               sum(Q) FILTER (WHERE circuit_usable) AS reactive_power,
               count(*) FILTER (WHERE circuit_usable) AS circuits_usable
        FROM pv GROUP BY 1, 2
    )
    SELECT s.site_id, s.t_aest, s.voltage, s.active_power, s.reactive_power,
           c.number_of_pv_circuits,
           (s.circuits_usable = c.number_of_pv_circuits) AS all_circuits_present
    FROM site_totals s
    JOIN circuits c USING (site_id)
    {day_filter}
    {"AND" if day_filter else "WHERE"} c.number_of_pv_circuits IN ({circuits_kept})
    """
    connection = duckdb.connect()
    try:
        connection.execute(f"SET memory_limit = '{memory_limit}'")
        connection.execute(f"SET threads = {int(threads)}")
        connection.execute("SET preserve_insertion_order = false")
        try:  # DuckDB refuses this inside Jupyter when ipywidgets is missing
            connection.execute("SET enable_progress_bar = false")
        except duckdb.Error:
            pass
        temporary = store.parent / "duckdb_tmp"
        temporary.mkdir(parents=True, exist_ok=True)
        connection.execute(f"SET temp_directory = '{temporary.as_posix()}'")
        intervals = connection.execute(sql).df()
    finally:
        connection.close()
    return _finish(intervals, settings)


def _finish(intervals: pandas.DataFrame, settings: JointSettings) -> pandas.DataFrame:
    """Add the rating, drop export-limited sites, add day / month / cohort, sort."""
    metadata = site_metadata()
    rating_column = _rating_column(settings)
    kept = metadata.loc[
        ~export_limited_sites(metadata, settings), ["site_id", rating_column]
    ]
    kept = kept.rename(columns={rating_column: "rating"})
    intervals = intervals.merge(kept, on="site_id", how="inner")
    timestamps = pandas.to_datetime(intervals["t_aest"])
    if getattr(timestamps.dt, "tz", None) is not None:
        timestamps = timestamps.dt.tz_localize(None)
    intervals["t_aest"] = timestamps
    intervals["day"] = timestamps.dt.strftime("%Y-%m-%d")
    intervals["month"] = timestamps.dt.strftime("%Y-%m")
    intervals["cohort"] = intervals["number_of_pv_circuits"].map({1: "1P", 3: "3P"})
    intervals["all_circuits_present"] = (
        intervals["all_circuits_present"].fillna(False).astype(bool)
    )
    intervals = intervals.sort_values(["site_id", "t_aest"]).reset_index(drop=True)
    return intervals[SITE_INTERVAL_COLUMNS]


def local_site_list(
    month: str, settings: JointSettings, cohort: str | None = None
) -> pandas.Series:
    """Site IDs with PV circuits in the month (after the export-limit exclusion), sorted."""
    import duckdb

    store = local_store_directory()
    files, utc_start, utc_end = sources._month_scan(store, month)
    circuits_kept = ", ".join(str(count) for count in COHORT_CIRCUITS[cohort])
    connection = duckdb.connect()
    try:
        sites = connection.execute(f"""
            SELECT site_id FROM read_parquet({files})
            WHERE circuit_type = 'pv_site_net'
              AND t_stamp >= TIMESTAMP '{utc_start}' AND t_stamp < TIMESTAMP '{utc_end}'
            GROUP BY site_id
            HAVING count(DISTINCT circuit_id) IN ({circuits_kept})
        """).df()
    finally:
        connection.close()
    metadata = site_metadata()
    excluded = set(metadata.loc[export_limited_sites(metadata, settings), "site_id"])
    return (
        sites.loc[~sites["site_id"].isin(excluded), "site_id"]
        .sort_values()
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# 3. Athena (built, not run yet)
# ---------------------------------------------------------------------------
def aws_site_intervals_sql(month: str, site_ids=None, site_sample=None) -> str:
    """
    Athena SQL for the same site-interval table, from `ts` and `meta_up23c`
    (solar_analytics_iceberg), for one AEST month. Same arithmetic as the
    Stage 2 builders (stage2_common.site_agg_cte) and standard_plots._aws_range,
    plus the all-circuits-present check of the local loader.
    Not run yet: check its cost with preview_sql first, and run the local vs
    AWS parity check on one month before any fleet run.
    """
    utc_start, utc_end = sources._month_bounds_utc(month)
    months = pandas.period_range(
        utc_start, utc_end - pandas.Timedelta(seconds=1), freq="M"
    )
    partitions = " OR ".join(
        f"(ts.year = {period.year} AND ts.month = {period.month})" for period in months
    )
    site_filter = _site_filter_sql(site_ids, site_sample).replace(
        "site_id", "m.site_id"
    )
    low_voltage, high_voltage = _VOLTAGE_RANGE
    return f"""
    WITH meta AS (
        SELECT circuit_id, max(site_id) AS site_id, max(circuit_polarity) AS circuit_polarity
        FROM meta_up23c WHERE is_pv = True GROUP BY circuit_id
    ),
    pv AS (
        SELECT m.site_id, ts.circuit_id, ts.t_stamp + INTERVAL '10' HOUR AS t_aest,
               ts.voltage AS V,
               ts.power * m.circuit_polarity / 1000.0 AS P,
               ts.energy_reactive * m.circuit_polarity / 1000.0 * 12 AS Q,
               (ts.voltage > {low_voltage} AND ts.voltage < {high_voltage}
                AND ts.power IS NOT NULL AND ts.energy_reactive IS NOT NULL) AS circuit_usable
        FROM ts JOIN meta m ON ts.circuit_id = m.circuit_id
        WHERE ts.is_pv = True AND ({partitions})
          AND ts.t_stamp >= TIMESTAMP '{utc_start}' AND ts.t_stamp < TIMESTAMP '{utc_end}'
          {site_filter}
    ),
    circuits AS (
        SELECT site_id, count(DISTINCT circuit_id) AS number_of_pv_circuits FROM pv GROUP BY 1
    ),
    site_totals AS (
        SELECT site_id, t_aest,
               avg(V) FILTER (WHERE circuit_usable) AS voltage,
               sum(P) FILTER (WHERE circuit_usable) AS active_power,
               sum(Q) FILTER (WHERE circuit_usable) AS reactive_power,
               count_if(circuit_usable) AS circuits_usable
        FROM pv GROUP BY 1, 2
    )
    SELECT s.site_id, s.t_aest, s.voltage, s.active_power, s.reactive_power,
           c.number_of_pv_circuits,
           (s.circuits_usable = c.number_of_pv_circuits) AS all_circuits_present
    FROM site_totals s JOIN circuits c ON s.site_id = c.site_id
    WHERE c.number_of_pv_circuits IN (1, 3)
    """


def load_site_intervals(
    month: str,
    settings: JointSettings,
    source: str = "local",
    allow_athena: bool = False,
    **options,
) -> pandas.DataFrame:
    """
    The site-interval table from the chosen source ("local" or "aws").
    "aws" costs Athena money: it refuses to run unless allow_athena=True.
    Options are passed to local_site_intervals (site_ids, site_sample, day, cohort, ...).
    """
    if source == "local":
        return local_site_intervals(month, settings, **options)
    if source == "aws":
        if not allow_athena:
            raise PermissionError(
                "Athena query not run: pass allow_athena=True after checking its cost."
            )
        from shared.aws_config import aq
        from shared.ciccada_config import SAI

        sql = aws_site_intervals_sql(
            month, options.get("site_ids"), options.get("site_sample")
        )
        intervals = aq(sql, database=SAI)
        return _finish(intervals, settings)
    raise ValueError(f"source must be 'local' or 'aws', got {source!r}")
