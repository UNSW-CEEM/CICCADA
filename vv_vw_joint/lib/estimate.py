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
2. estimate_scan_preview(month)        FREE (no Athena query): the size of the
                                       partitions' data files from an S3
                                       listing (upper bound), and the share of
                                       the three columns read, from a few
                                       Parquet footers (expected scan).
                                       The table is Iceberg, so Glue holds no
                                       partitions to filter on.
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

import uuid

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
        # t_stamp is timestamp(6) in the Iceberg table; UNLOAD to Parquet writes
        # milliseconds only, so it is cast (5-minute stamps lose nothing).
        "SELECT site_id, CAST(t_stamp AS timestamp(3)) AS t_stamp, uncurtailed_P\n"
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


#: Columns the estimate query reads.
QUERY_COLUMNS = ("site_id", "t_stamp", "uncurtailed_P")


def estimate_table_description() -> dict:
    """
    FREE (one Glue API call, no Athena query): the estimate table's type,
    location, Iceberg metadata file and partition keys as Glue records them.
    The Stage 1 build creates it as an Iceberg table PARTITIONED BY
    (year_p, month_p); Iceberg keeps the partitions in its own metadata, so
    Glue lists no partition keys and its partition filter does not work.
    """
    table, database = _table_and_database()
    return glue_table_description(database, table)


def glue_table_description(database: str, table: str) -> dict:
    """FREE (one Glue API call): type, location, Iceberg metadata file, partition keys."""
    from shared.aws_config import session

    glue = session.client("glue")
    found = glue.get_table(DatabaseName=database, Name=table)["Table"]
    parameters = found.get("Parameters", {})
    return {
        "database": database,
        "table": table,
        "table_type": parameters.get("table_type", found.get("TableType")),
        "location": found.get("StorageDescriptor", {}).get("Location"),
        "metadata_location": parameters.get("metadata_location"),
        "glue_partition_keys": [key["Name"] for key in found.get("PartitionKeys", [])],
    }


def _split_s3(path: str) -> tuple[str, str]:
    """'s3://bucket/key' -> ('bucket', 'key')."""
    bucket, _, key = path.removeprefix("s3://").partition("/")
    return bucket, key


def _list_data_files(location: str):
    """Every object under <location>/data/ as (key, size), with S3 list calls."""
    from shared.aws_config import session

    bucket, prefix = _split_s3(location.rstrip("/") + "/data/")
    paginator = session.client("s3").get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            yield bucket, item["Key"], item["Size"]


def _iceberg_snapshot_summary(metadata_location: str | None) -> dict:
    """The current snapshot's summary in the Iceberg metadata file (one S3 GET)."""
    import json

    from shared.aws_config import session

    if not metadata_location:
        return {}
    bucket, key = _split_s3(metadata_location)
    body = session.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
    metadata = json.loads(body)
    current = metadata.get("current-snapshot-id")
    for snapshot in metadata.get("snapshots", []):
        if snapshot.get("snapshot-id") == current:
            return snapshot.get("summary", {})
    return {}


def _column_share(bucket: str, keys: list[str], columns=QUERY_COLUMNS) -> float | None:
    """
    Share of the compressed bytes taken by `columns` (default QUERY_COLUMNS),
    from the footers of a few Parquet files (small S3 range reads; no Athena).
    None if unreadable.
    """
    try:
        import pyarrow.fs
        import pyarrow.parquet
        from shared.aws_config import REGION, session

        credentials = session.get_credentials().get_frozen_credentials()
        filesystem = pyarrow.fs.S3FileSystem(
            access_key=credentials.access_key,
            secret_key=credentials.secret_key,
            session_token=credentials.token,
            region=REGION,
        )
        wanted = {column.lower() for column in columns}
        total, needed = 0, 0
        for key in keys:
            metadata = pyarrow.parquet.ParquetFile(
                f"{bucket}/{key}", filesystem=filesystem
            ).metadata
            for group in range(metadata.num_row_groups):
                row_group = metadata.row_group(group)
                for column in range(row_group.num_columns):
                    chunk = row_group.column(column)
                    total += chunk.total_compressed_size
                    if chunk.path_in_schema.lower() in wanted:
                        needed += chunk.total_compressed_size
        return needed / total if total else None
    except Exception:
        return None


def estimate_scan_preview(
    month: str, files_for_column_share: int = 3
) -> pandas.DataFrame:
    """
    FREE size check (no Athena query; Glue, S3 listing and Parquet footers only).

    For each partition the query reads (year_p, month_p), the size of its data
    files on S3: an UPPER BOUND on the scan (all 17 columns; files of older
    snapshots not yet removed would be counted too). The column share from a
    few files' footers then gives the expected scan for the three columns
    read. Cost at ATHENA_AUD_PER_TB. attrs hold the table description and the
    Iceberg snapshot totals (compare the listed total with them: a much larger
    listing means old files are still on S3).
    """
    description = estimate_table_description()
    if not description["location"]:
        raise RuntimeError(f"No S3 location in Glue for {description['table']}.")
    wanted = {
        (year, month_number): f"year_p={year}/month_p={month_number}/"
        for year, month_number in partitions(month)
    }
    sizes = {partition: [0, 0] for partition in wanted}
    all_bytes, all_files, sample_keys, bucket = 0, 0, [], None
    for bucket, key, size in _list_data_files(description["location"]):
        if not key.endswith(".parquet"):
            continue
        all_bytes += size
        all_files += 1
        for partition, marker in wanted.items():
            if marker in key:
                sizes[partition][0] += size
                sizes[partition][1] += 1
                if len(sample_keys) < files_for_column_share:
                    sample_keys.append(key)
    if not any(files for _, files in sizes.values()):
        raise RuntimeError(
            "No data files found under the partition folders "
            f"{list(wanted.values())} in {description['location']}data/: the file "
            "layout differs from what this check expects. Stop and ask before "
            "any other size check."
        )
    share = _column_share(bucket, sample_keys) if sample_keys else None
    rows = [
        {
            "partition": f"year_p={year}, month_p={month_number}",
            "files": files,
            "gigabytes_all_columns": size / 1e9,
        }
        for (year, month_number), (size, files) in sizes.items()
    ]
    preview = pandas.DataFrame(rows)
    preview.loc[len(preview)] = {
        "partition": "total",
        "files": int(preview["files"].sum()),
        "gigabytes_all_columns": float(preview["gigabytes_all_columns"].sum()),
    }
    preview["upper_bound_cost_aud"] = (
        preview["gigabytes_all_columns"] / 1000 * ATHENA_AUD_PER_TB
    )
    if share is not None:
        preview["gigabytes_three_columns"] = preview["gigabytes_all_columns"] * share
        preview["expected_cost_aud"] = (
            preview["gigabytes_three_columns"] / 1000 * ATHENA_AUD_PER_TB
        )
    summary = _iceberg_snapshot_summary(description["metadata_location"])
    preview.attrs.update(
        description=description,
        column_share=share,
        listed_data_files=all_files,
        listed_gigabytes=all_bytes / 1e9,
        snapshot_data_files=summary.get("total-data-files"),
        snapshot_gigabytes=(
            int(summary["total-files-size"]) / 1e9
            if "total-files-size" in summary
            else None
        ),
    )
    return preview


# ---------------------------------------------------------------------------
# 3. The pull (Athena, only when allowed) and the cache
# ---------------------------------------------------------------------------
def _to_estimate_frame(raw: pandas.DataFrame) -> pandas.DataFrame:
    """
    site_id, t_stamp (UTC), uncurtailed_P -> site_id, t_aest (AEST, naive), estimate (kW).
    Column names are matched in lower case (Athena returns them lower-cased).
    """
    raw = raw.rename(columns=str.lower)
    timestamps = pandas.to_datetime(raw["t_stamp"])
    if getattr(timestamps.dt, "tz", None) is not None:
        timestamps = timestamps.dt.tz_convert("UTC").dt.tz_localize(None)
    return pandas.DataFrame(
        {
            "site_id": raw["site_id"].astype("int64").to_numpy(),
            "t_aest": (timestamps + _AEST_OFFSET).to_numpy(),
            "available_power_estimate": pandas.to_numeric(
                raw["uncurtailed_p"], errors="coerce"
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
    Read-only on the estimate table: one SELECT. The result is read in chunks
    (UNLOAD to Parquet in a new folder under the project's Athena results
    prefix, deleted once read) and written chunk by chunk, so memory stays bounded.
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
    _, database = _table_and_database()
    sql = estimate_sql(month, site_ids)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial.parquet")
    writer = None
    rows_written = 0
    try:
        for raw in unload_chunks(
            sql, database, f"vv_vw_joint_estimate/{month}", chunk_rows
        ):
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


def unload_chunks(sql: str, database: str, folder_label: str, chunk_rows: int):
    """
    Run one read-only Athena SELECT (COSTS MONEY: callers check permission
    first) and yield its result in DataFrame chunks. UNLOAD needs an empty
    folder: a new one under the project's Athena results prefix for every
    query. Only the query's result files are written there, and they are
    deleted once read (keep_files=False). No table is written.
    """
    import awswrangler
    from shared.aws_config import ATHENA_OUTPUT, session

    unload_folder = f"{ATHENA_OUTPUT.rstrip('/')}/{folder_label}_{uuid.uuid4().hex}/"
    chunks = awswrangler.athena.read_sql_query(
        sql,
        database=database,
        s3_output=unload_folder,
        boto3_session=session,
        ctas_approach=False,
        unload_approach=True,
        keep_files=False,
        chunksize=chunk_rows,
    )
    if isinstance(chunks, pandas.DataFrame):
        chunks = [chunks]
    yield from chunks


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
