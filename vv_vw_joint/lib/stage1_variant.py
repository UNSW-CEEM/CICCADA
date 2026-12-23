"""
Stage 1 GHI model without the two outcome-based rules: a sensitivity (notebook 07).
==============================================================================

The Stage 1 estimate in the cache (`stage1_ghi`) is the table
`all_uncurtailedpv_v2_flex_included`, built by
bms_sa_review/data_calc_write/stage1_ghi_pipeline/build_all_uncurtailedpv.py
(run_year, as notebook 01_run_stage1_pipeline ran it): the Milestone #3 GHI model
applied where

    1.  the site is in the MAPE < 50% list (mape_under50_sites_flex_included.csv)
    2.  a clear-sky reference exists (P_kw_norm_cs, from structured_data)
    3a. P_kw_norm_cs > 0.2      3b. GHI > 50
    3c. P_kw_norm > 0.05        3d. P_kw_norm <= P_kw_norm_cs

and floored at measured P. To match the pvlib headline (project note
pvlib_estimate_filters_rationale_2026-12-21), this sensitivity drops 3c and 3d,
the rules that select on the measured output, and keeps the rest.

Nothing in the Stage 1 pipeline is changed or rebuilt: one read-only SELECT
applies the same model table to the same inputs, with the same arithmetic
(estimate = P_kw_norm_cs x (a + b x GHI/GHI_cs) x normalization_capacity,
floored at measured P = P_kw_norm x normalization_capacity; no cap; no minimum
model-bin size, as notebook 01 ran it). Read-only on
    structured_data_v2_flex_included  (inputs, partitioned by year and month)
    pv_ghi_norm_model_v2_flex_included (model coefficients)
and the local MAPE site list. The result is UNLOADed to a new folder under the
project's Athena results prefix, read, and deleted (estimate.unload_chunks).

The query also returns whether each row passes 3c and 3d, so one pull gives
both versions and a parity check against the cached `stage1_ghi` (rows passing
3c and 3d must equal it).

Sources registered (pvlib_estimate.register, sites added up across pilots):
    "stage1_ghi_no_outcome_rules"      floored at measured P (for the assessment)
    "stage1_ghi_no_outcome_rules_raw"  the model as it is (for accuracy)
"""

from __future__ import annotations

import pandas

from vv_vw_joint.lib import _paths, estimate

SOURCE = "stage1_ghi_no_outcome_rules"
RAW_SOURCE = f"{SOURCE}_raw"

STRUCTURED_DATA = "structured_data_v2_flex_included"
MODEL = "pv_ghi_norm_model_v2_flex_included"
MAPE_SITE_LIST = (
    _paths.SHARED_RULES_PARENT
    / "data_calc_write"
    / "stage1_ghi_pipeline"
    / "mape_under50_sites_flex_included.csv"
)

#: Columns of structured_data the query reads (for the size check).
QUERY_COLUMNS = (
    "site_id",
    "t_stamp",
    "GHI",
    "GHI_cs",
    "P_kw_norm",
    "P_kw_norm_cs",
    "normalization_capacity",
    "year",
    "month",
)

TIME_BIN_MINUTES = 5


def _database() -> str:
    from shared.ciccada_config import SAI

    return SAI


def mape_sites() -> list[int]:
    """The Stage 1 quality gate's site list (read-only, local file)."""
    return sorted(int(site) for site in pandas.read_csv(MAPE_SITE_LIST)["site_id"])


def variant_sql(month: str, site_ids) -> str:
    """
    The read-only query for one AEST month and the given sites (those also in
    the MAPE list): rules 1, 2, 3a, 3b applied, 3c and 3d reported as a column.
    """
    gate = set(mape_sites())
    sites = sorted(int(site) for site in site_ids if int(site) in gate)
    if not sites:
        raise ValueError("None of the sites is in the Stage 1 MAPE site list.")
    start, end = estimate.utc_bounds(month)
    partitions = " OR ".join(
        f"(sd.year = {year} AND sd.month = {month_number})"
        for year, month_number in estimate.partitions(month)
    )
    site_list = ", ".join(str(site) for site in sites)
    return f"""
WITH eligible AS (
    SELECT
        sd.site_id,
        sd.t_stamp,
        CAST(CAST(date_trunc('minute', sd.t_stamp + interval '10' hour)
            - interval '1' minute * (minute(sd.t_stamp + interval '10' hour) % {TIME_BIN_MINUTES})
            AS TIME) AS VARCHAR) AS tod_bin,
        sd.GHI / sd.GHI_cs AS x,
        sd.P_kw_norm,
        sd.P_kw_norm_cs,
        sd.normalization_capacity
    FROM {STRUCTURED_DATA} sd
    WHERE ({partitions})
      AND sd.t_stamp >= TIMESTAMP '{start}' AND sd.t_stamp < TIMESTAMP '{end}'
      AND sd.P_kw_norm_cs > 0.2 AND sd.GHI > 50
      AND sd.site_id IN ({site_list})
),
applied AS (
    SELECT
        e.site_id,
        e.t_stamp,
        e.P_kw_norm * e.normalization_capacity AS p_kw,
        e.P_kw_norm_cs * (mo.a + mo.b * e.x) * e.normalization_capacity AS model_prediction_raw,
        (e.P_kw_norm > 0.05 AND e.P_kw_norm <= e.P_kw_norm_cs) AS passes_outcome_rules
    FROM eligible e
    JOIN {MODEL} mo ON e.site_id = mo.site_id AND e.tod_bin = mo.tod_bin
)
SELECT
    site_id,
    CAST(t_stamp AS timestamp(3)) AS t_stamp,
    model_prediction_raw,
    greatest(model_prediction_raw, coalesce(p_kw, model_prediction_raw)) AS uncurtailed_p,
    coalesce(passes_outcome_rules, false) AS passes_outcome_rules
FROM applied
WHERE model_prediction_raw IS NOT NULL
""".strip()


def scan_preview(month: str, files_for_column_share: int = 3) -> pandas.DataFrame:
    """
    FREE size check (Glue, S3 listing, Parquet footers; no Athena query): the
    data files of the structured_data partitions the month touches (upper
    bound) and the expected scan for the columns read, plus the model table
    (read whole). Raises ("stop and ask") if the layout is not year=/month=.
    """
    import re

    database = _database()
    rows = []
    sample_keys, bucket = [], None
    description = estimate.glue_table_description(database, STRUCTURED_DATA)
    wanted = {
        (year, month_number): [0, 0]
        for year, month_number in estimate.partitions(month)
    }
    pattern = re.compile(r"year=(\d{4})/month=(\d{1,2})/")
    recognised = 0
    for bucket, key, size in estimate._list_data_files(description["location"]):
        match = pattern.search(key)
        if not key.endswith(".parquet") or not match:
            continue
        recognised += 1
        partition = (int(match.group(1)), int(match.group(2)))
        if partition in wanted:
            wanted[partition][0] += size
            wanted[partition][1] += 1
            if len(sample_keys) < files_for_column_share:
                sample_keys.append(key)
    if not recognised:
        raise RuntimeError(
            f"No data file under a year=/month= folder for {STRUCTURED_DATA}: the "
            "layout differs from what this check expects. Stop and ask."
        )
    share = (
        estimate._column_share(bucket, sample_keys, QUERY_COLUMNS)
        if sample_keys
        else None
    )
    for (year, month_number), (size, files) in wanted.items():
        rows.append(
            {
                "table": STRUCTURED_DATA,
                "partition": f"{year}-{month_number:02d}",
                "files": files,
                "gigabytes_all_columns": size / 1e9,
                "gigabytes_columns_read": size / 1e9 * share if share else None,
            }
        )
    model_description = estimate.glue_table_description(database, MODEL)
    model_bytes, model_files = 0, 0
    for _, key, size in estimate._list_data_files(model_description["location"]):
        if key.endswith(".parquet"):
            model_bytes += size
            model_files += 1
    rows.append(
        {
            "table": MODEL,
            "partition": "whole table",
            "files": model_files,
            "gigabytes_all_columns": model_bytes / 1e9,
            "gigabytes_columns_read": model_bytes / 1e9,
        }
    )
    preview = pandas.DataFrame(rows)
    total = {
        "table": "total",
        "partition": "",
        "files": int(preview["files"].sum()),
        "gigabytes_all_columns": float(preview["gigabytes_all_columns"].sum()),
        "gigabytes_columns_read": float(
            preview["gigabytes_columns_read"].fillna(0).sum()
        ),
    }
    preview.loc[len(preview)] = total
    preview["upper_bound_cost_aud"] = (
        preview["gigabytes_all_columns"] / 1000 * estimate.ATHENA_AUD_PER_TB
    )
    preview["expected_cost_aud"] = (
        preview["gigabytes_columns_read"] / 1000 * estimate.ATHENA_AUD_PER_TB
    )
    preview.attrs.update(column_share=share, table_type=description.get("table_type"))
    return preview


def _to_frame(raw: pandas.DataFrame) -> pandas.DataFrame:
    """Athena result (lower-case columns, UTC) -> site_id, t_aest, both estimates, the rule column."""
    raw = raw.rename(columns=str.lower)
    times = pandas.to_datetime(raw["t_stamp"])
    if getattr(times.dt, "tz", None) is not None:
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    return pandas.DataFrame(
        {
            "site_id": raw["site_id"].astype("int64").to_numpy(),
            "t_aest": (times + pandas.Timedelta(hours=10)).to_numpy(),
            "uncurtailed_p": pandas.to_numeric(raw["uncurtailed_p"]).to_numpy(float),
            "model_prediction_raw": pandas.to_numeric(
                raw["model_prediction_raw"]
            ).to_numpy(float),
            "passes_outcome_rules": raw["passes_outcome_rules"].astype(bool).to_numpy(),
        }
    )


def pull_path(month: str):
    """Where the pulled rows are kept (outside the repository)."""
    return _paths.output_directory("cache") / f"{SOURCE}_rows_{month}.parquet"


def pull(month: str, site_ids, allow_athena: bool = False, chunk_rows: int = 2_000_000):
    """
    Run the query (COSTS MONEY: refuses unless allow_athena=True), keep the
    rows in the cache, register the two sources for these sites and return
    the rows. Rows already pulled for some of the sites are kept for the others.
    """
    if not allow_athena:
        raise PermissionError(
            "stage1_variant.pull runs an Athena query (costs money). Check the size "
            "with scan_preview(month), then call again with allow_athena=True."
        )
    sql = variant_sql(month, site_ids)
    parts = [
        _to_frame(raw)
        for raw in estimate.unload_chunks(
            sql, _database(), f"vv_vw_joint_stage1_variant/{month}", chunk_rows
        )
    ]
    rows = pandas.concat(parts, ignore_index=True).drop_duplicates(
        ["site_id", "t_aest"]
    )
    path = pull_path(month)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        kept = pandas.read_parquet(path)
        kept = kept.loc[~kept["site_id"].isin(set(int(s) for s in site_ids))]
        rows = pandas.concat([kept, rows], ignore_index=True)
    rows.sort_values(["site_id", "t_aest"]).to_parquet(path, index=False)
    register(month, rows, site_ids)
    return rows


def register(month: str, rows: pandas.DataFrame, site_ids=None) -> None:
    """Register the two sources from pulled rows (all rows: 3c and 3d not applied)."""
    from vv_vw_joint.lib import pvlib_estimate

    replaced = set(int(s) for s in site_ids) if site_ids is not None else None
    floored = rows.rename(columns={"uncurtailed_p": "available_power_estimate"})
    raw = rows.rename(columns={"model_prediction_raw": "available_power_estimate"})
    pvlib_estimate.register(month, floored, SOURCE, replace_sites=replaced)
    pvlib_estimate.register(month, raw, RAW_SOURCE, replace_sites=replaced)


def read_rows(month: str) -> pandas.DataFrame:
    """The pulled rows (raises FileNotFoundError if not pulled)."""
    return pandas.read_parquet(pull_path(month))


def parity_with_cached(month: str, rows: pandas.DataFrame) -> pandas.Series:
    """
    The rows passing 3c and 3d must be the cached `stage1_ghi` estimate: counts
    of rows matched, missing on either side, and the largest difference (kW).
    """
    sites = sorted(rows["site_id"].unique())
    cached = estimate.read_estimate(month, sites, estimate.DEFAULT_SOURCE)
    ours = rows.loc[
        rows["passes_outcome_rules"], ["site_id", "t_aest", "uncurtailed_p"]
    ]
    merged = ours.merge(cached, on=["site_id", "t_aest"], how="outer", indicator=True)
    both = merged["_merge"] == "both"
    difference = (
        merged.loc[both, "uncurtailed_p"] - merged.loc[both, "available_power_estimate"]
    ).abs()
    return pandas.Series(
        {
            "rows in both": int(both.sum()),
            "only in this query (3c, 3d applied)": int(
                (merged["_merge"] == "left_only").sum()
            ),
            "only in the cached stage1_ghi": int(
                (merged["_merge"] == "right_only").sum()
            ),
            "largest difference (kW)": float(difference.max())
            if both.any()
            else float("nan"),
            "rows added by dropping 3c and 3d": int(
                (~rows["passes_outcome_rules"]).sum()
            ),
        },
        name=f"parity with stage1_ghi, {month}",
    )
