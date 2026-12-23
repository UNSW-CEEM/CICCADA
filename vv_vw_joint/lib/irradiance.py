"""
BoM satellite irradiance for the pvlib pilot: grid points, pull, cache and read.
==============================================================================

Source: Athena table `bom_nci.solar` (Himawari, 10-minute, daylight only).
Columns confirmed on 21 Dec 2026: time, latitude, longitude,
surface_global_irradiance, direct_normal_irradiance, surface_diffuse_irradiance,
quality_mask, cloud_type, cloud_optical_depth, solar_elevation, solar_azimuth,
postcode, year, month. `time` is UTC (as the Stage 1 pipeline treats it).

Sites are matched to BoM grid points exactly as the Stage 1 pipeline does
(meta_up23c n_lat / n_long, equality join); here the local store's copy of
those columns (ami_circuit_metadata) is used.

Three steps, so the cost is always seen before it is paid (as estimate.py):

1. bom_sql(year, month, points)     one UTC partition (year, month), named
                                    columns, the grid points listed.
2. bom_scan_preview(months)         FREE (Glue, S3 listing, Parquet footers):
                                    the size of the partitions read and the
                                    expected scan for the columns read.
3. pull_bom(months, points,         runs one query per UTC partition ONLY with
       allow_athena=True)           allow_athena=True; results cached outside
                                    the repository:
                                    %LOCALAPPDATA%/ciccada/vv_vw_joint/cache/
                                    bom/<YYYY-MM>_utc/part_<id>.parquet
                                    Points already cached for a partition are
                                    not pulled again. The scan is set by the
                                    partition and columns, not by the number
                                    of points: pull all the points you will
                                    need in one go.

read_bom(points, start, end) reads the cache back with DuckDB, in AEST.
"""

from __future__ import annotations

import re
import uuid

import pandas

from vv_vw_joint.lib import _paths, estimate

BOM_DATABASE = "bom_nci"
BOM_TABLE = "solar"

#: Columns the pull reads (and their names in the cache).
BOM_COLUMNS = (
    "time",
    "latitude",
    "longitude",
    "surface_global_irradiance",
    "direct_normal_irradiance",
    "surface_diffuse_irradiance",
    "quality_mask",
    "solar_elevation",
)

_AEST_OFFSET = pandas.Timedelta(hours=10)

#: Grid coordinates are matched as the Stage 1 pipeline matches them, by
#: equality; the literals are written with this many decimals.
_COORDINATE_DECIMALS = 8


# ---------------------------------------------------------------------------
# 1. Sites and their BoM grid points (local store, free)
# ---------------------------------------------------------------------------
def site_grid_points(site_ids=None) -> pandas.DataFrame:
    """
    One row per site: site coordinates and capacities (ami_site_metadata) and
    the BoM grid point of its PV circuits (ami_circuit_metadata n_lat / n_long,
    the columns the Stage 1 pipeline joins on). grid_points_disagree is True
    when the site's PV circuits carry different grid points (the first is used).
    """
    import duckdb

    from vv_vw_joint.lib import data

    store = data.local_store_directory()
    site_filter = ""
    if site_ids is not None:
        listed = ", ".join(str(int(site)) for site in sorted(set(site_ids)))
        site_filter = f"AND site_id IN ({listed})" if listed else "AND FALSE"
    connection = duckdb.connect()
    try:
        circuits = connection.execute(f"""
            SELECT site_id,
                   min(n_lat) AS bom_latitude,
                   min(n_long) AS bom_longitude,
                   max(distance_km) AS grid_distance_km,
                   (count(DISTINCT n_lat) > 1 OR count(DISTINCT n_long) > 1)
                       AS grid_points_disagree
            FROM read_parquet('{(store / "ami_circuit_metadata.parquet").as_posix()}')
            WHERE circuit_type = 'pv_site_net' {site_filter}
            GROUP BY site_id
        """).df()
    finally:
        connection.close()
    metadata = data.site_metadata()[
        [
            "site_id",
            "latitude",
            "longitude",
            "dc_capacity_kw",
            "ac_capacity_kw",
            "inverter_count",
            "n_pv_phases",
        ]
    ].rename(columns={"latitude": "site_latitude", "longitude": "site_longitude"})
    return (
        circuits.merge(metadata, on="site_id", how="left")
        .sort_values("site_id")
        .reset_index(drop=True)
    )


def unique_points(grid: pandas.DataFrame) -> list[tuple[float, float]]:
    """The distinct (latitude, longitude) BoM grid points of a site_grid_points table."""
    points = grid[["bom_latitude", "bom_longitude"]].dropna().drop_duplicates()
    return sorted(
        (float(latitude), float(longitude)) for latitude, longitude in points.to_numpy()
    )


# ---------------------------------------------------------------------------
# 2. Partitions, the query and its free size check
# ---------------------------------------------------------------------------
def utc_partitions(months) -> list[tuple[int, int]]:
    """UTC (year, month) partitions the AEST months touch, sorted and unique."""
    found = set()
    for month in months:
        found.update(estimate.partitions(month))
    return sorted(found)


def _points_predicate(points) -> str:
    if not points:
        raise ValueError("At least one grid point is needed.")
    places = _COORDINATE_DECIMALS
    return " OR ".join(
        f"(latitude = {latitude:.{places}f} AND longitude = {longitude:.{places}f})"
        for latitude, longitude in points
    )


def bom_sql(year: int, month: int, points) -> str:
    """
    Athena SQL for one UTC partition of bom_nci.solar: the BOM_COLUMNS of the
    given grid points. `time` is cast to timestamp(3) for the Parquet UNLOAD.
    """
    columns = ", ".join(
        "CAST(time AS timestamp(3)) AS time" if column == "time" else column
        for column in BOM_COLUMNS
    )
    return (
        f"SELECT {columns}\n"
        f"FROM {BOM_TABLE}\n"
        f"WHERE year = {int(year)} AND month = {int(month)}\n"
        f"  AND ({_points_predicate(points)})"
    )


def bom_sql_preview(sql: str, max_points: int = 3) -> str:
    """The SQL with a long point list shortened, for printing."""
    head, marker, tail = sql.partition("AND ((")
    if not marker:
        return sql
    clauses = tail.rstrip(")").split(") OR (")
    if len(clauses) <= max_points:
        return sql
    shown = ") OR (".join(clauses[:max_points])
    return f"{head}{marker}{shown}) OR ... {len(clauses):,} grid points)"


def bom_table_description() -> dict:
    """FREE (one Glue call): bom_nci.solar type, location and partition keys."""
    return estimate.glue_table_description(BOM_DATABASE, BOM_TABLE)


def _list_objects(location: str):
    """Every object under an S3 location as (bucket, key, size), with S3 list calls."""
    from shared.aws_config import session

    bucket, prefix = estimate._split_s3(location.rstrip("/") + "/")
    paginator = session.client("s3").get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            yield bucket, item["Key"], item["Size"]


_PARTITION_FOLDER = re.compile(r"year=(\d{4})/month=(\d{1,2})/")


def bom_scan_preview(months, files_for_column_share: int = 3) -> pandas.DataFrame:
    """
    FREE size check (no Athena query): for each UTC partition the pull reads,
    the size of its data files (all columns; an upper bound on the scan) from
    an S3 listing of the table's location, and the expected scan for the
    BOM_COLUMNS from a few Parquet footers. Cost at estimate.ATHENA_AUD_PER_TB,
    per query; one query per partition. Raises ("stop and ask") if no file sits
    under a year=/month= folder, i.e. the layout differs from what this expects.
    """
    description = bom_table_description()
    if not description["location"]:
        raise RuntimeError("No S3 location in Glue for bom_nci.solar.")
    wanted = set(utc_partitions(months))
    sizes = {partition: [0, 0] for partition in wanted}
    sample_keys, bucket, recognised = [], None, 0
    for bucket, key, size in _list_objects(description["location"]):
        if not key.endswith(".parquet"):
            continue
        match = _PARTITION_FOLDER.search(key)
        if not match:
            continue
        recognised += 1
        partition = (int(match.group(1)), int(match.group(2)))
        if partition in sizes:
            sizes[partition][0] += size
            sizes[partition][1] += 1
            if len(sample_keys) < files_for_column_share:
                sample_keys.append(key)
    if not recognised:
        raise RuntimeError(
            f"No Parquet file under a year=/month= folder in {description['location']}: "
            "the file layout differs from what this check expects. Stop and ask "
            "before any other size check."
        )
    share = (
        estimate._column_share(bucket, sample_keys, BOM_COLUMNS)
        if sample_keys
        else None
    )
    preview = pandas.DataFrame(
        [
            {
                "partition_utc": f"{year}-{month_number:02d}",
                "files": files,
                "gigabytes_all_columns": size / 1e9,
            }
            for (year, month_number), (size, files) in sorted(sizes.items())
        ]
    )
    preview.loc[len(preview)] = {
        "partition_utc": "total",
        "files": int(preview["files"].sum()),
        "gigabytes_all_columns": float(preview["gigabytes_all_columns"].sum()),
    }
    preview["upper_bound_cost_aud"] = (
        preview["gigabytes_all_columns"] / 1000 * estimate.ATHENA_AUD_PER_TB
    )
    if share is not None:
        preview["gigabytes_columns_read"] = preview["gigabytes_all_columns"] * share
        preview["expected_cost_aud"] = (
            preview["gigabytes_columns_read"] / 1000 * estimate.ATHENA_AUD_PER_TB
        )
    preview.attrs.update(
        description=description,
        column_share=share,
        files_in_partition_folders=recognised,
    )
    return preview


# ---------------------------------------------------------------------------
# 3. The pull (Athena, only when allowed) and the cache
# ---------------------------------------------------------------------------
def cache_directory(year: int, month: int):
    """Cache folder for one UTC partition (outside the repository)."""
    return _paths.output_directory("cache") / "bom" / f"{year}-{month:02d}_utc"


def cached_points(year: int, month: int) -> set[tuple[float, float]]:
    """
    Grid points already pulled for one UTC partition: those listed in the
    pull records (`pulled_points_*.parquet`, written after every query, also
    when it returned no rows) and those with rows in the data files.
    """
    import duckdb

    folder = cache_directory(year, month)
    sources = [
        (folder / pattern).as_posix()
        for pattern in ("part_*.parquet", "pulled_points_*.parquet")
        if folder.exists() and any(folder.glob(pattern))
    ]
    if not sources:
        return set()
    connection = duckdb.connect()
    try:
        found = connection.execute(
            " UNION ".join(
                f"SELECT DISTINCT latitude, longitude FROM read_parquet('{source}')"
                for source in sources
            )
        ).df()
    finally:
        connection.close()
    return {
        (round(float(latitude), 6), round(float(longitude), 6))
        for latitude, longitude in found.to_numpy()
    }


def missing_points(year: int, month: int, points) -> list[tuple[float, float]]:
    """The points not yet cached for one UTC partition."""
    have = cached_points(year, month)
    return [
        point
        for point in points
        if (round(point[0], 6), round(point[1], 6)) not in have
    ]


def _to_bom_frame(raw: pandas.DataFrame) -> pandas.DataFrame:
    """Athena result -> cache columns (lower case; time as naive UTC)."""
    raw = raw.rename(columns=str.lower)
    frame = raw[list(BOM_COLUMNS)].copy()
    times = pandas.to_datetime(frame["time"])
    if getattr(times.dt, "tz", None) is not None:
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    frame["time"] = times.astype("datetime64[ms]")
    for column in BOM_COLUMNS[1:]:
        frame[column] = pandas.to_numeric(frame[column], errors="coerce")
    return frame


def any_rows_cached() -> bool:
    """True if any BoM data rows are cached (a query has worked before)."""
    folder = _paths.output_directory("cache") / "bom"
    return folder.exists() and any(folder.glob("*_utc/part_*.parquet"))


def _is_empty_result(error: Exception) -> bool:
    """awswrangler raises EmptyDataFrame when an UNLOAD returns no rows."""
    return type(error).__name__ == "EmptyDataFrame"


POINTS_PER_QUERY = 200
"""Grid points per Athena query. All 2,370 fleet points in one query (a SQL
text of about 150 KB, one OR clause per point) failed with an Athena internal
error (INTERNAL_ERROR_QUERY_ENGINE), so each partition is pulled in batches."""


def point_batches(points, points_per_query: int = POINTS_PER_QUERY) -> list[list]:
    """The points sorted by latitude, then longitude, in batches."""
    ordered = sorted(points)
    return [
        ordered[start : start + points_per_query]
        for start in range(0, len(ordered), points_per_query)
    ]


def pull_bom(
    months,
    points,
    allow_athena: bool = False,
    chunk_rows: int = 2_000_000,
    stop_on_empty: bool = True,
    points_per_query: int = POINTS_PER_QUERY,
) -> pandas.DataFrame:
    """
    Pull bom_nci.solar for the grid points and the UTC partitions the AEST
    months touch into the cache: per partition, one query per batch of
    `points_per_query` points. Returns a table of what was done per query.
    Costs Athena money: refuses unless allow_athena=True (when anything is
    missing). Read-only: SELECTs only.

    Each batch is saved and recorded as soon as its query finishes, so a pull
    that stops resumes with the batches not done yet.

    A query that returns no rows is recorded (so those points are not queried
    again for that partition). If no BoM rows have been cached yet by any
    query, an empty result may mean the query itself is wrong, so the pull
    stops there (stop_on_empty=True) instead of paying for the others.
    """
    import pyarrow
    import pyarrow.parquet

    plan = []
    for year, month_number in utc_partitions(months):
        missing = missing_points(year, month_number, points)
        plan.append((year, month_number, missing))
    if any(missing for _, _, missing in plan) and not allow_athena:
        raise PermissionError(
            "pull_bom runs Athena queries (costs money). Check the size with "
            "bom_scan_preview(months), then call again with allow_athena=True."
        )
    done = []
    for year, month_number, missing in plan:
        label = f"{year}-{month_number:02d}"
        if not missing:
            done.append(
                {"partition_utc": label, "batch": None, "pulled_points": 0, "rows": 0}
            )
            continue
        folder = cache_directory(year, month_number)
        folder.mkdir(parents=True, exist_ok=True)
        batches = point_batches(missing, points_per_query)
        for number, batch in enumerate(batches, start=1):
            target = folder / f"part_{uuid.uuid4().hex}.parquet"
            partial = target.with_suffix(".partial")
            writer, rows = None, 0
            try:
                for raw in estimate.unload_chunks(
                    bom_sql(year, month_number, batch),
                    BOM_DATABASE,
                    f"vv_vw_joint_bom/{label}",
                    chunk_rows,
                ):
                    table = pyarrow.Table.from_pandas(
                        _to_bom_frame(raw), preserve_index=False
                    )
                    if writer is None:
                        writer = pyarrow.parquet.ParquetWriter(partial, table.schema)
                    writer.write_table(table)
                    rows += table.num_rows
            except Exception as error:
                if not _is_empty_result(error):
                    if writer is not None:
                        writer.close()
                        partial.unlink(missing_ok=True)
                    raise
            if writer is not None:
                writer.close()
                partial.rename(target)
            _record_pull(folder, target.stem.removeprefix("part_"), batch)
            print(
                f"BoM UTC {label}: batch {number} of {len(batches)}, "
                f"{len(batch)} points, {rows:,} rows",
                flush=True,
            )
            done.append(
                {
                    "partition_utc": label,
                    "batch": number,
                    "pulled_points": len(batch),
                    "rows": rows,
                }
            )
            if rows == 0 and stop_on_empty and not any_rows_cached():
                raise RuntimeError(
                    f"The query for UTC {label} returned no rows and no BoM rows are "
                    "cached from any earlier query, so the query itself may be wrong. "
                    "Stopped before paying for the others. Pull one month known to "
                    "have data first (e.g. pull_bom(['2025-01'], ...)). This empty "
                    "batch is recorded and will not be queried again."
                )
    return pandas.DataFrame(done)


def _record_pull(folder, pull_id: str, points) -> None:
    """Record which points a query covered (also when it returned no rows)."""
    pandas.DataFrame(
        {
            "latitude": [float(latitude) for latitude, _ in points],
            "longitude": [float(longitude) for _, longitude in points],
        }
    ).to_parquet(folder / f"pulled_points_{pull_id}.parquet", index=False)


def read_bom(points, start, end) -> pandas.DataFrame:
    """
    Cached BoM rows for the grid points between AEST start (inclusive) and end
    (exclusive), with t_aest = time (UTC) + 10 h and the direct horizontal
    irradiance DNI x sin(solar elevation). Partitions not cached are skipped.
    """
    import duckdb

    start, end = pandas.Timestamp(start), pandas.Timestamp(end)
    utc_start, utc_end = start - _AEST_OFFSET, end - _AEST_OFFSET
    months = pandas.period_range(start, end - pandas.Timedelta(seconds=1), freq="M")
    folders = [
        cache_directory(year, month_number)
        for year, month_number in utc_partitions(str(period) for period in months)
    ]
    patterns = [
        (folder / "part_*.parquet").as_posix()
        for folder in folders
        if folder.exists() and any(folder.glob("part_*.parquet"))
    ]
    if not patterns:
        return pandas.DataFrame(
            columns=[*BOM_COLUMNS, "t_aest", "direct_horizontal_irradiance"]
        )
    point_frame = pandas.DataFrame(list(points), columns=["latitude", "longitude"])
    connection = duckdb.connect()
    try:
        connection.register("wanted_points", point_frame)
        frame = connection.execute(f"""
            SELECT DISTINCT b.*
            FROM read_parquet({patterns}) AS b
            JOIN wanted_points AS w
              ON abs(b.latitude - w.latitude) < 1e-6 AND abs(b.longitude - w.longitude) < 1e-6
            WHERE b.time >= TIMESTAMP '{utc_start}' AND b.time < TIMESTAMP '{utc_end}'
        """).df()
    finally:
        connection.close()
    frame["t_aest"] = pandas.to_datetime(frame["time"]) + _AEST_OFFSET
    frame["direct_horizontal_irradiance"] = frame["direct_normal_irradiance"] * (
        numpy_sin_degrees(frame["solar_elevation"])
    )
    return frame.sort_values(["latitude", "longitude", "t_aest"]).reset_index(drop=True)


def numpy_sin_degrees(values):
    """sin of angles in degrees (vectorised)."""
    import numpy

    return numpy.sin(numpy.radians(numpy.asarray(values, dtype=float)))


# ---------------------------------------------------------------------------
# 4. Checks on the pulled data
# ---------------------------------------------------------------------------
def closure_check(bom: pandas.DataFrame) -> pandas.DataFrame:
    """
    How well GHI = DHI + DNI x sin(elevation) holds (W/m2 and % of GHI), by
    quality_mask: a check that the three components are consistent.
    """
    frame = bom.dropna(
        subset=[
            "surface_global_irradiance",
            "surface_diffuse_irradiance",
            "direct_horizontal_irradiance",
        ]
    )
    reconstructed = (
        frame["surface_diffuse_irradiance"] + frame["direct_horizontal_irradiance"]
    )
    difference = reconstructed - frame["surface_global_irradiance"]
    table = pandas.DataFrame(
        {
            "quality_mask": frame["quality_mask"],
            "absolute_difference": difference.abs(),
            "percent_of_ghi": (
                difference.abs()
                / frame["surface_global_irradiance"].where(
                    frame["surface_global_irradiance"] > 50
                )
                * 100
            ),
        }
    )
    return table.groupby("quality_mask", dropna=False).agg(
        rows=("absolute_difference", "size"),
        median_absolute_difference=("absolute_difference", "median"),
        p95_absolute_difference=("absolute_difference", lambda s: s.quantile(0.95)),
        median_percent_of_ghi=("percent_of_ghi", "median"),
    )
