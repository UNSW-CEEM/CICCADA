"""
Available-power estimate: pull, cache and read (phase 3).
==============================================================================

The estimate is the Stage 1 GHI estimate of available PV power
(`uncurtailed_P`, kW, site total) in the Athena table `all_uncurtailedpv`
(ciccada_config TABLES; today `all_uncurtailedpv_v2_flex_included`), the same
table the standard plots read for one site (`sources._aws_estimate`).

Three steps, each its own function, so the cost is always seen before it is paid:

1. estimate_sql(month, site_ids)       the query, partition-pruned
                                       (year_p / month_p), three columns.
2. estimate_scan_preview(month)        FREE: the size of the partitions' files
                                       from Glue and S3 listings (no Athena
                                       query). An upper bound on the scan: the
                                       query reads only three columns.
3. pull_estimate(month, site_ids,      runs the query ONLY with
       allow_athena=True)              allow_athena=True, and writes the result
                                       to a parquet cache outside the
                                       repository, chunk by chunk:
                                       %LOCALAPPDATA%/ciccada/vv_vw_joint/cache/
                                       estimate_<source>_<month>.parquet
                                       A cached month is never pulled again.

read_estimate(month, site_ids) then reads the cache for the sites of one chunk
of a month run (DuckDB, so a whole month is never held in memory).

The estimate is pluggable: any parquet file with the columns
    site_id, t_aest (AEST, naive), available_power_estimate (kW)
can be registered as another source with register_estimate_file(...) and
selected by name in the pipeline (estimate_source=...).

Runs where the AWS login is (Bernardo's machine): needs the `ciccada` SSO
profile (shared.aws_config). Nothing here runs Athena unless asked.
"""

from __future__ import annotations

import pandas

from vv_vw_joint.lib import _paths

#: The default estimate source: the Stage 1 GHI estimate.
DEFAULT_SOURCE = "stage1_ghi"

#: Australian Eastern Standard Time offset (the project's time base; no DST).
_AEST_OFFSET = pandas.Timedelta(hours=10)

#: Approximate Athena price in Sydney, AUD per TB scanned (shared/aws_config.py note).
ATHENA_AUD_PER_TB = 8.0

ESTIMATE_COLUMNS = ["site_id", "t_aest", "available_power_estimate"]


# ---------------------------------------------------------------------------
# 1. Paths and time bounds
# ---------------------------------------------------------------------------
def cache_path(month: str, source: str = DEFAULT_SOURCE):
    """Where the estimate for one AEST month is cached (outside the repository)."""
    return _paths.output_directory("cache") / f"estimate_{source}_{month}.parquet"


def register_estimate_file(month: str, path, source: str) -> None:
    """
    Use another estimate (pluggable): copy a parquet file with the columns
    site_id, t_aest (AEST, naive) and available_power_estimate (kW) into the
    cache under the name `source`, after checking its columns.
    """
    frame = pandas.read_parquet(path)
    missing = set(ESTIMATE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Estimate file is missing columns: {sorted(missing)}")
    target = cache_path(month, source)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame[ESTIMATE_COLUMNS].to_parquet(target, index=False)


def utc_bounds(month: str) -> tuple[pandas.Timestamp, pandas.Timestamp]:
    """UTC [start, end) of one AEST month (AEST = UTC + 10 h)."""
    start = pandas.Timestamp(f"{month}-01")
    end = start + pandas.offsets.MonthBegin(1)
    return start - _AEST_OFFSET, end - _AEST_OFFSET


def partitions(month: str) -> list[tuple[int, int]]:
    """(year_p, month_p) partitions an AEST month touches (the UTC month before, too)."""
    start, end = utc_bounds(month)
    months = pandas.period_range(start, end - pandas.Timedelta(seconds=1), freq="M")
    return [(period.year, period.month) for period in months]


# ---------------------------------------------------------------------------
# 2. The query and its free size check
# ---------------------------------------------------------------------------
def _table_and_database():
    from shared.ciccada_config import SAI, TABLES

    return TABLES["all_uncurtailedpv"], SAI


def estimate_sql(month: str, site_ids=None) -> str:
    """
    Athena SQL for the estimate of one AEST month: partition-pruned, three
    columns, optionally limited to the given sites (fewer rows returned; the
    scan is set by the partitions and columns, not by the site filter).
    """
    table, _ = _table_and_database()
    start, end = utc_bounds(month)
    partition_filter = " OR ".join(
        f"(year_p = {year} AND month_p = {month_number})"
        for year, month_number in partitions(month)
    )
    site_filter = ""
    if site_ids is not None:
        site_list = ", ".join(str(int(site_id)) for site_id in sorted(set(site_ids)))
        site_filter = f"\n  AND site_id IN ({site_list})"
    return (
        "SELECT site_id, t_stamp, uncurtailed_P\n"
        f"FROM {table}\n"
        f"WHERE ({partition_filter})\n"
        f"  AND t_stamp >= TIMESTAMP '{start}' AND t_stamp < TIMESTAMP '{end}'"
        f"{site_filter}"
    )


def sql_preview(sql: str, max_site_ids: int = 5) -> str:
    """The SQL with a long site list shortened, for printing."""
    marker = "site_id IN ("
    if marker not in sql:
        return sql
    head, tail = sql.split(marker, 1)
    inside, rest = tail.split(")", 1)
    values = inside.split(", ")
    if len(values) <= max_site_ids:
        return sql
    shown = ", ".join(values[:max_site_ids])
    return f"{head}{marker}{shown}, ... {len(values):,} sites){rest}"


def estimate_scan_preview(month: str) -> pandas.DataFrame:
    """
    FREE size check (no Athena query; Glue and S3 listings only): the total
    size of the files in the partitions the query reads. It is an upper bound
    on the bytes scanned (the query reads 3 of the table's columns), with the
    cost at ATHENA_AUD_PER_TB. Returns one row per partition plus a total.
    Raises if the table has no Glue partitions (an Iceberg table keeps them in
    its own metadata): then say so and ask before any other check.
    """
    import awswrangler
    from shared.aws_config import session

    table, database = _table_and_database()
    rows = []
    for year, month_number in partitions(month):
        found = awswrangler.catalog.get_partitions(
            database=database,
            table=table,
            expression=f"year_p = '{year}' AND month_p = '{month_number}'",
            boto3_session=session,
        )
        if not found:
            found = awswrangler.catalog.get_partitions(
                database=database,
                table=table,
                expression=f"year_p = {year} AND month_p = {month_number}",
                boto3_session=session,
            )
        if not found:
            raise RuntimeError(
                f"No Glue partition year_p={year}, month_p={month_number} for {table}: "
                "the table may keep its partitions in Iceberg metadata. Stop and ask "
                "before any other size check."
            )
        total_bytes, number_of_files = 0, 0
        for location in found:
            objects = awswrangler.s3.list_objects(location, boto3_session=session)
            sizes = awswrangler.s3.size_objects(objects, boto3_session=session)
            total_bytes += sum(size or 0 for size in sizes.values())
            number_of_files += len(objects)
        rows.append(
            {
                "partition": f"year_p={year}, month_p={month_number}",
                "files": number_of_files,
                "gigabytes": total_bytes / 1e9,
            }
        )
    preview = pandas.DataFrame(rows)
    total_gigabytes = float(preview["gigabytes"].sum())
    preview.loc[len(preview)] = {
        "partition": "total (upper bound on the scan)",
        "files": int(preview["files"].sum()),
        "gigabytes": total_gigabytes,
    }
    preview["upper_bound_cost_aud"] = preview["gigabytes"] / 1000 * ATHENA_AUD_PER_TB
    return preview


# ---------------------------------------------------------------------------
# 3. The pull (Athena, only when allowed) and the cache
# ---------------------------------------------------------------------------
def _to_estimate_frame(raw: pandas.DataFrame) -> pandas.DataFrame:
    """site_id, t_stamp (UTC), uncurtailed_P -> site_id, t_aest (AEST, naive), estimate (kW)."""
    timestamps = pandas.to_datetime(raw["t_stamp"])
    if getattr(timestamps.dt, "tz", None) is not None:
        timestamps = timestamps.dt.tz_convert("UTC").dt.tz_localize(None)
    return pandas.DataFrame(
        {
            "site_id": raw["site_id"].astype("int64").to_numpy(),
            "t_aest": (timestamps + _AEST_OFFSET).to_numpy(),
            "available_power_estimate": pandas.to_numeric(
                raw["uncurtailed_P"], errors="coerce"
            ).to_numpy(dtype=float),
        }
    )


def pull_estimate(
    month: str,
    site_ids=None,
    allow_athena: bool = False,
    overwrite: bool = False,
    chunk_rows: int = 2_000_000,
):
    """
    Pull the estimate for one AEST month into the cache and return the cache path.

    Costs Athena money: refuses unless allow_athena=True. A month already
    cached is returned without a query (overwrite=True to pull again).
    The result is read in chunks (UNLOAD to Parquet in the project's Athena
    results prefix) and written chunk by chunk, so memory stays bounded.
    Duplicated (site_id, t_aest) rows keep the first value.
    """
    import pyarrow
    import pyarrow.parquet

    target = cache_path(month)
    if target.exists() and not overwrite:
        return target
    if not allow_athena:
        raise PermissionError(
            "pull_estimate runs an Athena query (costs money). Check the size with "
            "estimate_scan_preview(month), then call again with allow_athena=True."
        )
    import awswrangler
    from shared.aws_config import ATHENA_OUTPUT, session

    _, database = _table_and_database()
    sql = estimate_sql(month, site_ids)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial.parquet")
    writer = None
    rows_written = 0
    try:
        chunks = awswrangler.athena.read_sql_query(
            sql,
            database=database,
            s3_output=ATHENA_OUTPUT,
            boto3_session=session,
            ctas_approach=False,
            unload_approach=True,
            chunksize=chunk_rows,
        )
        if isinstance(chunks, pandas.DataFrame):
            chunks = [chunks]
        for raw in chunks:
            frame = _to_estimate_frame(raw)
            table = pyarrow.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pyarrow.parquet.ParquetWriter(partial, table.schema)
            writer.write_table(table)
            rows_written += len(frame)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise RuntimeError(f"The estimate query returned no rows for {month}.")
    _deduplicate(partial, target)
    partial.unlink(missing_ok=True)
    return target


def _deduplicate(source_path, target_path) -> None:
    """Keep one row per (site_id, t_aest), sorted, with DuckDB (bounded memory)."""
    import duckdb

    connection = duckdb.connect()
    try:
        connection.execute(f"""
            COPY (
                SELECT site_id, t_aest, any_value(available_power_estimate) AS available_power_estimate
                FROM read_parquet('{source_path.as_posix()}')
                GROUP BY site_id, t_aest
                ORDER BY site_id, t_aest
            ) TO '{target_path.as_posix()}' (FORMAT PARQUET)
        """)
    finally:
        connection.close()


def is_cached(month: str, source: str = DEFAULT_SOURCE) -> bool:
    """True if the estimate for the month is in the cache."""
    return cache_path(month, source).exists()


def read_estimate(
    month: str, site_ids=None, source: str = DEFAULT_SOURCE
) -> pandas.DataFrame:
    """
    The cached estimate for one AEST month (site_id, t_aest, available_power_estimate
    in kW), optionally for some sites only. Raises FileNotFoundError if the
    month has not been pulled (or registered).
    """
    import duckdb

    path = cache_path(month, source)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found: pull the estimate first (notebook 04, section 1)."
        )
    start = pandas.Timestamp(f"{month}-01")
    end = start + pandas.offsets.MonthBegin(1)
    site_filter = ""
    if site_ids is not None:
        site_list = ", ".join(str(int(site_id)) for site_id in sorted(set(site_ids)))
        if not site_list:
            return pandas.DataFrame(columns=ESTIMATE_COLUMNS)
        site_filter = f"AND site_id IN ({site_list})"
    connection = duckdb.connect()
    try:
        frame = connection.execute(f"""
            SELECT site_id, t_aest, available_power_estimate
            FROM read_parquet('{path.as_posix()}')
            WHERE t_aest >= TIMESTAMP '{start}' AND t_aest < TIMESTAMP '{end}'
            {site_filter}
        """).df()
    finally:
        connection.close()
    frame["t_aest"] = pandas.to_datetime(frame["t_aest"])
    return frame
