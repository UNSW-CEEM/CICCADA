"""Solar Analytics result-table construction and threshold plots."""

from math import isfinite
from pathlib import Path

import polars as pl

SITE_CONFORMANCE_NAME = "site_conformance.csv"
SITE_CONFORMANCE_FINAL_TABLE_NAME = "site_conformance_final_table.csv"
SITE_CONFORMANCE_TIME_DISTRIBUTION_NAME = "site_conformance_time_distribution.csv"
SITE_CONFORMANCE_TOD_DISTRIBUTION_NAME = "site_conformance_tod_distribution.csv"
SITE_RECONNECTION_SUMMARY_NAME = "reconnection_summary_times.csv"
CONFORMANCE_EXCLUSIONS_NAME = "conformance_exclusions.csv"

SITE_CONFORMANCE_SCHEMA = {
    "site_id": pl.Int64,
    "threshold_method": pl.Utf8,
    "los_calculated_threshold_used": pl.Float64,
    "ov1_calculated_threshold_used": pl.Float64,
    "los_lowest_disconnect_voltage": pl.Float64,
    "ov1_lowest_disconnect_voltage": pl.Float64,
    "los_lowest_disconnect_threshold_used": pl.Float64,
    "ov1_lowest_disconnect_threshold_used": pl.Float64,
    "los_calculated_responsible_count": pl.Int64,
    "los_calculated_conformant_count": pl.Int64,
    "los_calculated_conformance_pct": pl.Float64,
    "los_calculated_pass": pl.Boolean,
    "ov1_calculated_responsible_count": pl.Int64,
    "ov1_calculated_conformant_count": pl.Int64,
    "ov1_calculated_conformance_pct": pl.Float64,
    "ov1_calculated_pass": pl.Boolean,
    "overall_calculated_responsible_count": pl.Int64,
    "overall_calculated_conformant_count": pl.Int64,
    "overall_calculated_conformance_pct": pl.Float64,
    "overall_calculated_pass": pl.Boolean,
    "los_disconnect_support_added_count": pl.Int64,
    "ov1_disconnect_support_added_count": pl.Int64,
    "los_disconnect_supported_responsible_count": pl.Int64,
    "los_disconnect_supported_conformant_count": pl.Int64,
    "los_disconnect_supported_conformance_pct": pl.Float64,
    "los_disconnect_supported_pass": pl.Boolean,
    "ov1_disconnect_supported_responsible_count": pl.Int64,
    "ov1_disconnect_supported_conformant_count": pl.Int64,
    "ov1_disconnect_supported_conformance_pct": pl.Float64,
    "ov1_disconnect_supported_pass": pl.Boolean,
    "overall_disconnect_supported_responsible_count": pl.Int64,
    "overall_disconnect_supported_conformant_count": pl.Int64,
    "overall_disconnect_supported_conformance_pct": pl.Float64,
    "overall_disconnect_supported_pass": pl.Boolean,
    "los_lowest_disconnect_responsible_count": pl.Int64,
    "los_lowest_disconnect_conformant_count": pl.Int64,
    "los_lowest_disconnect_conformance_pct": pl.Float64,
    "los_lowest_disconnect_pass": pl.Boolean,
    "ov1_lowest_disconnect_responsible_count": pl.Int64,
    "ov1_lowest_disconnect_conformant_count": pl.Int64,
    "ov1_lowest_disconnect_conformance_pct": pl.Float64,
    "ov1_lowest_disconnect_pass": pl.Boolean,
    "overall_lowest_disconnect_responsible_count": pl.Int64,
    "overall_lowest_disconnect_conformant_count": pl.Int64,
    "overall_lowest_disconnect_conformance_pct": pl.Float64,
    "overall_lowest_disconnect_pass": pl.Boolean,
}

CLUSTER_TYPE_SCHEMA = {
    "los_cluster_type": pl.Utf8,
    "ov1_cluster_type": pl.Utf8,
}

CLASSIFIED_SITE_CONFORMANCE_SCHEMA = {
    **SITE_CONFORMANCE_SCHEMA,
    **CLUSTER_TYPE_SCHEMA,
    "overall_conformance_category": pl.Utf8,
}

# Column order matches lso_anti_islanding_conformance_daily in both EC2 runners.
SITE_DAILY_CONFORMANCE_SCHEMA = {
    "year": pl.Int32,
    "month": pl.Int32,
    "day": pl.Int32,
    "site_id": pl.Int64,
    "threshold_method": pl.Utf8,
    "los_calculated_threshold_used": pl.Float64,
    "ov1_calculated_threshold_used": pl.Float64,
    "los_lowest_disconnect_voltage": pl.Float64,
    "ov1_lowest_disconnect_voltage": pl.Float64,
    "los_lowest_disconnect_threshold_used": pl.Float64,
    "ov1_lowest_disconnect_threshold_used": pl.Float64,
    "los_calculated_responsible_count": pl.Int64,
    "los_calculated_conformant_count": pl.Int64,
    "ov1_calculated_responsible_count": pl.Int64,
    "ov1_calculated_conformant_count": pl.Int64,
    "overall_calculated_responsible_count": pl.Int64,
    "overall_calculated_conformant_count": pl.Int64,
    "calculated_disconnected_below_threshold_count": pl.Int64,
    "calculated_disconnected_unknown_voltage_count": pl.Int64,
    "los_disconnect_support_added_count": pl.Int64,
    "ov1_disconnect_support_added_count": pl.Int64,
    "los_disconnect_supported_responsible_count": pl.Int64,
    "los_disconnect_supported_conformant_count": pl.Int64,
    "ov1_disconnect_supported_responsible_count": pl.Int64,
    "ov1_disconnect_supported_conformant_count": pl.Int64,
    "overall_disconnect_supported_responsible_count": pl.Int64,
    "overall_disconnect_supported_conformant_count": pl.Int64,
    "disconnect_supported_disconnected_below_threshold_count": pl.Int64,
    "disconnect_supported_disconnected_unknown_voltage_count": pl.Int64,
    "los_lowest_disconnect_responsible_count": pl.Int64,
    "los_lowest_disconnect_conformant_count": pl.Int64,
    "ov1_lowest_disconnect_responsible_count": pl.Int64,
    "ov1_lowest_disconnect_conformant_count": pl.Int64,
    "overall_lowest_disconnect_responsible_count": pl.Int64,
    "overall_lowest_disconnect_conformant_count": pl.Int64,
    "lowest_disconnect_disconnected_below_threshold_count": pl.Int64,
    "lowest_disconnect_disconnected_unknown_voltage_count": pl.Int64,
}

SITE_CONFORMANCE_TIME_DISTRIBUTION_SCHEMA = {
    "site_id": pl.Int64,
    "threshold_method": pl.Utf8,
    "case": pl.Utf8,
    "eligible_timestamp_count": pl.Int64,
    "conformant_timestamp_count": pl.Int64,
    "disconnect_support_timestamp_count": pl.Int64,
    "non_conformant_timestamp_count": pl.Int64,
    "conformant_pct": pl.Float64,
    "non_conformant_pct": pl.Float64,
    "disconnected_below_threshold_count": pl.Int64,
    "disconnected_unknown_voltage_count": pl.Int64,
}

SITE_CONFORMANCE_TOD_DISTRIBUTION_SCHEMA = {
    "site_id": pl.Int64,
    "time_of_day_bin": pl.Utf8,
    "eligible_timestamp_count": pl.Int64,
    "eligible_threshold_timestamp_count": pl.Int64,
    "disconnect_support_timestamp_count": pl.Int64,
    "conformant_timestamp_count": pl.Int64,
    "non_conformant_timestamp_count": pl.Int64,
    "disconnected_below_threshold_count": pl.Int64,
    "disconnected_unknown_voltage_count": pl.Int64,
    "large_negative_power_timestamp_count": pl.Int64,
    "within_tolerance_negative_power_timestamp_count": pl.Int64,
    "positive_site_power_timestamp_count": pl.Int64,
    "zero_site_power_timestamp_count": pl.Int64,
}

SITE_RECONNECTION_SUMMARY_SCHEMA = {
    "site_id": pl.Int64,
    "reconnection_times_seconds": pl.List(pl.Float64),
    "unresolved_event_count": pl.Int64,
    "unresolved_recovery_observed_count": pl.Int64,
    "unresolved_no_recovery_observed_count": pl.Int64,
    "unresolved_no_voltage_clearance_count": pl.Int64,
}

CONFORMANCE_EXCLUSIONS_SCHEMA = {
    "site_id": pl.Int64,
    "exclusion_scope": pl.Utf8,
    "day": pl.Date,
    "reason": pl.Utf8,
    "common_power_v10m_coverage_pct": pl.Float64,
    "rows_common_power_v10m": pl.Int64,
    "rows_with_power": pl.Int64,
    "rows_with_v10m": pl.Int64,
    "qualifying_timestamps": pl.Int64,
    "expected_timestamps": pl.Int64,
    "total_rows": pl.Int64,
    "coverage_threshold_pct": pl.Float64,
}


def build_site_reconnection_summary(
    site_id,
    site_day_edges,
    *,
    los_threshold,
    ov1_threshold,
):
    """Summarize Phase A events using the same rules as SAPN2022 and EBM.

    Either voltage must reach its calculated threshold at the disconnection
    or the preceding reading. Measure from the first reading where both
    voltages fall below threshold to the first qualifying reconnection.
    Clearance and reconnection in the same reading give a zero-second delay.

    A new disconnection or day end closes an unfinished event. Count it as
    1a if recovery was observed or 1b otherwise. A qualifying reconnection
    without observed voltage clearance counts as category 2.
    """
    if any(
        value is None or not isfinite(value) for value in (los_threshold, ov1_threshold)
    ):
        raise ValueError("Finite calculated LOS and OV1 thresholds are required.")

    reconnection_times_seconds = []
    unresolved_event_count = 0
    unresolved_recovery_observed_count = 0
    unresolved_no_recovery_observed_count = 0
    unresolved_no_voltage_clearance_count = 0

    for day_info in site_day_edges:
        edge_frame = day_info["frame"]
        if edge_frame.is_empty():
            continue

        observations = edge_frame.with_columns(
            (
                (pl.col("v10m_avg") >= los_threshold)
                | (pl.col("vinst_max") >= ov1_threshold)
            )
            .fill_null(False)
            .alias("_voltage_responsible"),
            (
                (pl.col("v10m_avg") < los_threshold)
                & (pl.col("vinst_max") < ov1_threshold)
            )
            .fill_null(False)
            .alias("_voltage_clear"),
        ).select(
            "local_tstamp",
            "is_disc",
            "disconnect_edge",
            "reconnect_edge",
            "_voltage_clear",
            (
                pl.col("disconnect_edge")
                & (
                    pl.col("_voltage_responsible")
                    | pl.col("_voltage_responsible").shift(1).fill_null(False)
                )
            ).alias("_eligible_disconnection"),
        )

        pending_event = False
        clearance_timestamp = None
        recovery_observed = False
        for row in observations.iter_rows(named=True):
            if row["disconnect_edge"]:
                if pending_event:
                    unresolved_event_count += 1
                    if recovery_observed:
                        unresolved_recovery_observed_count += 1
                    else:
                        unresolved_no_recovery_observed_count += 1
                pending_event = row["_eligible_disconnection"]
                clearance_timestamp = None
                recovery_observed = False

            if not pending_event:
                continue

            if row["is_disc"] is False:
                recovery_observed = True

            if clearance_timestamp is None and row["_voltage_clear"]:
                clearance_timestamp = row["local_tstamp"]

            if row["reconnect_edge"]:
                if clearance_timestamp is None:
                    unresolved_event_count += 1
                    unresolved_no_voltage_clearance_count += 1
                else:
                    reconnection_times_seconds.append(
                        (row["local_tstamp"] - clearance_timestamp).total_seconds()
                    )
                pending_event = False
                clearance_timestamp = None

        if pending_event:
            unresolved_event_count += 1
            if recovery_observed:
                unresolved_recovery_observed_count += 1
            else:
                unresolved_no_recovery_observed_count += 1

    return pl.DataFrame(
        {
            "site_id": [site_id],
            "reconnection_times_seconds": [reconnection_times_seconds],
            "unresolved_event_count": [unresolved_event_count],
            "unresolved_recovery_observed_count": [unresolved_recovery_observed_count],
            "unresolved_no_recovery_observed_count": [
                unresolved_no_recovery_observed_count
            ],
            "unresolved_no_voltage_clearance_count": [
                unresolved_no_voltage_clearance_count
            ],
        },
        schema=SITE_RECONNECTION_SUMMARY_SCHEMA,
    )


def write_site_reconnection_summary_csv(summary, path, *, append=False):
    """Write a site summary or append a batch with the delay list in one CSV field."""
    rows = summary.with_columns(
        pl.format(
            "[{}]",
            pl.col("reconnection_times_seconds")
            .list.eval(pl.element().cast(pl.Utf8))
            .list.join(", "),
        ).alias("reconnection_times_seconds")
    )
    with path.open("ab" if append else "wb") as output_file:
        rows.write_csv(output_file, include_header=not append)


def add_disconnect_voltage_lists(site_summary, phase_a_records):
    """Add JSON lists of attributed LOS and OV1 disconnect voltages by site."""
    list_columns = [
        "all_los_disconnect_voltages",
        "all_ov1_disconnect_voltages",
    ]
    if phase_a_records.is_empty():
        return site_summary.with_columns(
            [pl.lit("[]").alias(column) for column in list_columns]
        )

    voltage_lists = (
        phase_a_records.group_by("site_id")
        .agg(
            pl.col("v10m_disc")
            .filter(pl.col("mechanism") == "LOS")
            .drop_nulls()
            .sort()
            .alias(list_columns[0]),
            pl.col("vinst_disc")
            .filter(pl.col("mechanism") == "OV1")
            .drop_nulls()
            .sort()
            .alias(list_columns[1]),
        )
        .with_columns(
            [
                pl.format(
                    "[{}]",
                    pl.col(column)
                    .list.eval(pl.element().cast(pl.Utf8))
                    .list.join(", "),
                ).alias(column)
                for column in list_columns
            ]
        )
    )
    return site_summary.join(voltage_lists, on="site_id", how="left").with_columns(
        pl.col(list_columns).fill_null("[]")
    )


def build_site_conformance_table(
    phase_b_calculated,
    phase_b_disconnect_supported,
    phase_b_lowest_disconnect,
):
    """Combine the three Phase B cases for each site and threshold method."""
    calculated = phase_b_calculated["site_conformance"]
    supported = phase_b_disconnect_supported["site_conformance"]
    lowest = phase_b_lowest_disconnect["site_conformance"]
    if calculated.is_empty() and supported.is_empty() and lowest.is_empty():
        return pl.DataFrame(schema={**SITE_CONFORMANCE_SCHEMA, **CLUSTER_TYPE_SCHEMA})
    if calculated.is_empty() or supported.is_empty() or lowest.is_empty():
        raise ValueError("All three Phase B cases are required for site reporting.")

    keys = ["site_id", "threshold_method"]

    def case_metrics(case):
        return [
            pl.col(f"{scope}_{metric}").alias(f"{scope}_{case}_{metric}")
            for scope in ("los", "ov1", "overall")
            for metric in (
                "responsible_count",
                "conformant_count",
                "conformance_pct",
                "pass",
            )
        ]

    calculated = calculated.select(
        *keys,
        pl.col("los_threshold_used").alias("los_calculated_threshold_used"),
        pl.col("ov1_threshold_used").alias("ov1_calculated_threshold_used"),
        "los_lowest_disconnect_voltage",
        "ov1_lowest_disconnect_voltage",
        "los_cluster_type",
        "ov1_cluster_type",
        *case_metrics("calculated"),
    )
    supported = supported.select(
        *keys,
        "los_disconnect_support_added_count",
        "ov1_disconnect_support_added_count",
        "los_disconnect_supported_responsible_count",
        "los_disconnect_supported_conformant_count",
        "los_disconnect_supported_conformance_pct",
        "los_disconnect_supported_pass",
        "ov1_disconnect_supported_responsible_count",
        "ov1_disconnect_supported_conformant_count",
        "ov1_disconnect_supported_conformance_pct",
        "ov1_disconnect_supported_pass",
        "overall_disconnect_supported_responsible_count",
        "overall_disconnect_supported_conformant_count",
        "overall_disconnect_supported_conformance_pct",
        "overall_disconnect_supported_pass",
    )
    lowest = lowest.select(
        *keys,
        pl.col("los_threshold_used").alias("los_lowest_disconnect_threshold_used"),
        pl.col("ov1_threshold_used").alias("ov1_lowest_disconnect_threshold_used"),
        *case_metrics("lowest_disconnect"),
    )
    combined = calculated.join(
        supported, on=keys, how="inner", validate="1:1", maintain_order="left"
    ).join(lowest, on=keys, how="inner", validate="1:1", maintain_order="left")
    if not (combined.height == calculated.height == supported.height == lowest.height):
        raise ValueError("Phase B cases have different site IDs or threshold methods.")
    return combined


def build_site_daily_conformance_table(
    phase_b_calculated,
    phase_b_disconnect_supported,
    phase_b_lowest_disconnect,
):
    """Return one row per local day for a site's three Phase B cases.

    Thresholds are fixed across the site's days. Only the disconnect-supported
    case adds support timestamps to both responsible and conformant counts.
    """
    calculated_detail = phase_b_calculated["site_conformance_timestamp_detail"]
    # Preserve the site ID width inferred when mapping the site's circuits.
    schema = {
        **SITE_DAILY_CONFORMANCE_SCHEMA,
        "site_id": calculated_detail.schema.get("site_id", pl.Int64),
    }
    if calculated_detail.is_empty():
        return pl.DataFrame(schema=schema)

    keys = ["event_day", "site_id"]

    def daily_counts(detail, case):
        counts = []
        for scope in ("los", "ov1"):
            support = pl.col(f"{scope}_disconnect_support_added")
            if case == "disconnect_supported":
                counts.append(
                    support.sum().alias(f"{scope}_disconnect_support_added_count")
                )
            for metric in ("responsible", "conformant"):
                flag = pl.col(f"{scope}_{metric}")
                if case == "disconnect_supported":
                    flag = flag.cast(pl.Int64) + support.cast(pl.Int64)
                counts.append(
                    flag.sum().cast(pl.Int64).alias(f"{scope}_{case}_{metric}_count")
                )

        return (
            detail.group_by(keys)
            .agg(
                *counts,
                pl.col("disconnected_below_threshold")
                .sum()
                .alias(f"{case}_disconnected_below_threshold_count"),
                pl.col("disconnected_unknown_voltage")
                .sum()
                .alias(f"{case}_disconnected_unknown_voltage_count"),
            )
            .with_columns(
                (
                    pl.col(f"los_{case}_{metric}_count")
                    + pl.col(f"ov1_{case}_{metric}_count")
                ).alias(f"overall_{case}_{metric}_count")
                for metric in ("responsible", "conformant")
            )
        )

    daily_calculated = daily_counts(calculated_detail, "calculated")
    daily_supported = daily_counts(
        phase_b_disconnect_supported["site_conformance_timestamp_detail"],
        "disconnect_supported",
    )
    daily_lowest = daily_counts(
        phase_b_lowest_disconnect["site_conformance_timestamp_detail"],
        "lowest_disconnect",
    )
    calculated = phase_b_calculated["site_conformance"].row(0, named=True)
    lowest = phase_b_lowest_disconnect["site_conformance"].row(0, named=True)
    return (
        daily_calculated.join(daily_supported, on=keys, how="inner")
        .join(daily_lowest, on=keys, how="inner")
        .with_columns(
            year=pl.col("event_day").dt.year(),
            month=pl.col("event_day").dt.month(),
            day=pl.col("event_day").dt.day(),
            threshold_method=pl.lit(calculated["threshold_method"]),
            los_calculated_threshold_used=pl.lit(calculated["los_threshold_used"]),
            ov1_calculated_threshold_used=pl.lit(calculated["ov1_threshold_used"]),
            los_lowest_disconnect_voltage=pl.lit(
                calculated["los_lowest_disconnect_voltage"]
            ),
            ov1_lowest_disconnect_voltage=pl.lit(
                calculated["ov1_lowest_disconnect_voltage"]
            ),
            los_lowest_disconnect_threshold_used=pl.lit(lowest["los_threshold_used"]),
            ov1_lowest_disconnect_threshold_used=pl.lit(lowest["ov1_threshold_used"]),
        )
        .select(list(schema))
        .cast(schema)
        .sort(["site_id", "year", "month", "day"])
    )


def add_overall_conformance_category(site_conformance):
    """Classify sites without changing any Phase B pass flags."""
    high_variability = pl.any_horizontal(
        pl.col("los_cluster_type") == "multimodal",
        pl.col("ov1_cluster_type") == "multimodal",
    ).fill_null(False)
    supported = pl.col("overall_disconnect_supported_pass")
    return site_conformance.with_columns(
        pl.when(high_variability)
        .then(pl.lit("non_conformant_variability"))
        .when(supported & pl.col("overall_calculated_pass"))
        .then(pl.lit("conformant"))
        .when(supported)
        .then(pl.lit("conformant_erratic"))
        .when(~supported)
        .then(pl.lit("non_conformant"))
        .otherwise(pl.lit("unassessed"))
        .alias("overall_conformance_category")
    )


def build_sola_site_conformance(results, *, schema=CLASSIFIED_SITE_CONFORMANCE_SCHEMA):
    """Validate and format one conformance row per Phase A site in the cohort or batch."""
    site_conformance = results["site_conformance"]
    site_thresholds = results["site_thresholds"]
    if site_conformance.is_empty() and site_thresholds.is_empty():
        return pl.DataFrame(schema=schema)
    if site_conformance.is_empty() or site_thresholds.is_empty():
        raise ValueError(
            "SolA conformance and threshold tables must contain the same sites."
        )

    matched = site_conformance.select("site_id").join(
        site_thresholds.select("site_id"),
        on="site_id",
        how="inner",
        validate="1:1",
    )
    if not (matched.height == site_thresholds.height == site_conformance.height):
        raise ValueError(
            "SolA conformance and threshold tables have different site IDs."
        )

    return (
        site_conformance.select(list(schema)).cast(schema, strict=False).sort("site_id")
    )


def build_site_conformance_tod_distribution(timestamp_detail):
    """Aggregate per-site counts by the existing five-minute local timestamps."""
    if timestamp_detail.is_empty():
        return pl.DataFrame(schema=SITE_CONFORMANCE_TOD_DISTRIBUTION_SCHEMA)

    return (
        timestamp_detail.with_columns(
            [
                pl.col("local_tstamp").dt.strftime("%H:%M").alias("time_of_day_bin"),
                (pl.col("los_responsible") | pl.col("ov1_responsible")).alias(
                    "_eligible_threshold"
                ),
                (
                    pl.col("los_disconnect_support_added")
                    | pl.col("ov1_disconnect_support_added")
                ).alias("_disconnect_support"),
                (pl.col("los_conformant") | pl.col("ov1_conformant")).alias(
                    "_base_conformant"
                ),
            ]
        )
        .group_by(["site_id", "time_of_day_bin"])
        .agg(
            [
                (
                    pl.col("_eligible_threshold").sum()
                    + pl.col("_disconnect_support").sum()
                )
                .cast(pl.Int64)
                .alias("eligible_timestamp_count"),
                pl.col("_eligible_threshold")
                .sum()
                .cast(pl.Int64)
                .alias("eligible_threshold_timestamp_count"),
                pl.col("_disconnect_support")
                .sum()
                .cast(pl.Int64)
                .alias("disconnect_support_timestamp_count"),
                (pl.col("_base_conformant").sum() + pl.col("_disconnect_support").sum())
                .cast(pl.Int64)
                .alias("conformant_timestamp_count"),
                (pl.col("_eligible_threshold").sum() - pl.col("_base_conformant").sum())
                .cast(pl.Int64)
                .alias("non_conformant_timestamp_count"),
                pl.col("disconnected_below_threshold")
                .sum()
                .cast(pl.Int64)
                .alias("disconnected_below_threshold_count"),
                pl.col("disconnected_unknown_voltage")
                .sum()
                .cast(pl.Int64)
                .alias("disconnected_unknown_voltage_count"),
                pl.col("large_negative_power_timestamp")
                .sum()
                .cast(pl.Int64)
                .alias("large_negative_power_timestamp_count"),
                pl.col("within_tolerance_negative_power_timestamp")
                .sum()
                .cast(pl.Int64)
                .alias("within_tolerance_negative_power_timestamp_count"),
                pl.col("positive_site_power_timestamp")
                .sum()
                .cast(pl.Int64)
                .alias("positive_site_power_timestamp_count"),
                pl.col("zero_site_power_timestamp")
                .sum()
                .cast(pl.Int64)
                .alias("zero_site_power_timestamp_count"),
            ]
        )
        .select(list(SITE_CONFORMANCE_TOD_DISTRIBUTION_SCHEMA))
        .cast(SITE_CONFORMANCE_TOD_DISTRIBUTION_SCHEMA, strict=False)
        .sort(["site_id", "time_of_day_bin"])
    )


def build_method_conformance_final_table(site_conformance):
    """Summarize categories using each case's own assessed sites."""
    category = pl.col("overall_conformance_category")
    high_variability = category == "non_conformant_variability"

    def summarize(case):
        passed = pl.col(f"overall_{case}_pass")
        assessed = passed.is_not_null()
        conformant = passed.fill_null(False) & ~high_variability
        erratic = (
            category == "conformant_erratic"
            if case == "disconnect_supported"
            else pl.lit(False)
        )
        return site_conformance.group_by("threshold_method", maintain_order=True).agg(
            pl.lit(case).alias("Case"),
            pl.col("site_id").n_unique().alias("Eligible Sites After Filtering"),
            assessed.sum().alias("Sites Assessed"),
            (~assessed).sum().alias("Unassessed Sites"),
            (conformant & ~erratic).sum().alias("Conformant Sites"),
            (conformant & erratic).sum().alias("Conformant (Erratic) Sites"),
            (assessed & high_variability)
            .sum()
            .alias("Non-Conformant (High Variability) Sites"),
            (~passed & ~high_variability).sum().alias("Non-Conformant Sites"),
            conformant.sum().alias("Total Conformant Sites"),
            (assessed & ~conformant).sum().alias("Total Non-Conformant Sites"),
        )

    cases = ("calculated", "disconnect_supported", "lowest_disconnect")
    percentage_labels = {
        "Conformant Sites": "Conformant",
        "Conformant (Erratic) Sites": "Conformant (Erratic)",
        "Non-Conformant (High Variability) Sites": "Non-Conformant (High Variability)",
        "Non-Conformant Sites": "Non-Conformant",
        "Total Non-Conformant Sites": "Total Non-Conformance",
        "Total Conformant Sites": "Total Conformance",
    }
    return (
        pl.concat([summarize(case) for case in cases])
        .rename({"threshold_method": "Method Used"})
        .with_columns(
            (pl.col(count) / pl.col("Sites Assessed") * 100.0)
            .round(2)
            .alias(f"{label} Percentage (% of Assessed)")
            for count, label in percentage_labels.items()
        )
    )


def build_sola_conformance_exclusions(results):
    rows = []
    for reason, site_ids in results["skipped_sites"].items():
        rows.extend(
            {
                "site_id": site_id,
                "exclusion_scope": "site",
                "day": None,
                "reason": reason,
            }
            for site_id in site_ids
        )
    rows.extend(
        {**row, "exclusion_scope": "site_day"} for row in results["excluded_day_rows"]
    )
    if not rows:
        return pl.DataFrame(schema=CONFORMANCE_EXCLUSIONS_SCHEMA)
    return pl.DataFrame(
        [
            {column: row.get(column) for column in CONFORMANCE_EXCLUSIONS_SCHEMA}
            for row in rows
        ],
        schema=CONFORMANCE_EXCLUSIONS_SCHEMA,
        strict=False,
    ).sort(["site_id", "exclusion_scope", "day"], nulls_last=True)


def write_sola_threshold_distribution_plots(phase_a, output_dir):
    if phase_a.is_empty():
        return
    # EC2 daily reporting uses this module without needing a plotting backend.
    from solar_analytics_workflow.plotting import (
        plot_site_threshold_distribution,
        plot_site_threshold_distribution_extremes,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for mechanism, voltage_column, prefix in (
        ("LOS", "v10m_disc", "los"),
        ("OV1", "vinst_disc", "ov1"),
    ):
        stats = (
            phase_a.filter(pl.col("mechanism") == mechanism)
            .group_by("site_id")
            .agg(
                [
                    pl.col(voltage_column).min().alias("min_v"),
                    pl.col(voltage_column).median().alias("median_v"),
                    pl.col(voltage_column).max().alias("max_v"),
                    pl.col(voltage_column).std().alias("std_v"),
                    pl.len().alias("n_events"),
                ]
            )
        )
        plot_site_threshold_distribution(
            stats,
            title=f"{mechanism} Thresholds Across Assessed Sites — Min / Median / Max (Std on right)",
            save_path=output_dir / f"{prefix}_threshold_distribution.png",
        )
        plot_site_threshold_distribution_extremes(
            stats,
            title=f"{mechanism} Thresholds — Lowest 20 Std Sites (n_events >= 3)",
            save_path=output_dir / f"{prefix}_threshold_lowest20_std.png",
            highest_std=False,
            min_events=3,
            n_sites=20,
        )
        plot_site_threshold_distribution_extremes(
            stats,
            title=f"{mechanism} Thresholds — Highest 20 Std Sites (n_events >= 3)",
            save_path=output_dir / f"{prefix}_threshold_highest20_std.png",
            highest_std=True,
            min_events=3,
            n_sites=20,
        )
