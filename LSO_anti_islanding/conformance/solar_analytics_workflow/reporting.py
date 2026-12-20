"""Solar Analytics result-table construction and threshold plots."""

from pathlib import Path

import polars as pl
from solar_analytics_workflow.plotting import (
    plot_site_threshold_distribution,
    plot_site_threshold_distribution_extremes,
)

SITE_CONFORMANCE_NAME = "site_conformance.csv"
SITE_CONFORMANCE_FINAL_TABLE_NAME = "site_conformance_final_table.csv"
SITE_CONFORMANCE_TIME_DISTRIBUTION_NAME = "site_conformance_time_distribution.csv"
SITE_CONFORMANCE_TOD_DISTRIBUTION_NAME = "site_conformance_tod_distribution.csv"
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

# The Trino runners still use SITE_CONFORMANCE_SCHEMA for their existing tables.
LOCAL_SITE_CONFORMANCE_SCHEMA = {
    **SITE_CONFORMANCE_SCHEMA,
    "los_cluster_type": pl.Utf8,
    "ov1_cluster_type": pl.Utf8,
    "overall_conformance_category": pl.Utf8,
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


def build_site_conformance_table(
    phase_b_calculated,
    phase_b_disconnect_supported,
    phase_b_lowest_disconnect,
):
    calculated_conformance = (
        phase_b_calculated["site_conformance"]
        .select(
            [
                "site_id",
                "threshold_method",
                "los_threshold_used",
                "ov1_threshold_used",
                "los_lowest_disconnect_voltage",
                "ov1_lowest_disconnect_voltage",
                "los_responsible_count",
                "los_conformant_count",
                "los_conformance_pct",
                "los_pass",
                "ov1_responsible_count",
                "ov1_conformant_count",
                "ov1_conformance_pct",
                "ov1_pass",
                "overall_responsible_count",
                "overall_conformant_count",
                "overall_conformance_pct",
                "overall_pass",
            ]
        )
        .rename(
            {
                "los_threshold_used": "los_calculated_threshold_used",
                "ov1_threshold_used": "ov1_calculated_threshold_used",
                "los_responsible_count": "los_calculated_responsible_count",
                "los_conformant_count": "los_calculated_conformant_count",
                "los_conformance_pct": "los_calculated_conformance_pct",
                "los_pass": "los_calculated_pass",
                "ov1_responsible_count": "ov1_calculated_responsible_count",
                "ov1_conformant_count": "ov1_calculated_conformant_count",
                "ov1_conformance_pct": "ov1_calculated_conformance_pct",
                "ov1_pass": "ov1_calculated_pass",
                "overall_responsible_count": "overall_calculated_responsible_count",
                "overall_conformant_count": "overall_calculated_conformant_count",
                "overall_conformance_pct": "overall_calculated_conformance_pct",
                "overall_pass": "overall_calculated_pass",
            }
        )
    )
    disconnect_supported_conformance = phase_b_disconnect_supported[
        "site_conformance"
    ].select(
        [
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
        ]
    )
    lowest_disconnect_conformance = (
        phase_b_lowest_disconnect["site_conformance"]
        .select(
            [
                "los_threshold_used",
                "ov1_threshold_used",
                "los_responsible_count",
                "los_conformant_count",
                "los_conformance_pct",
                "los_pass",
                "ov1_responsible_count",
                "ov1_conformant_count",
                "ov1_conformance_pct",
                "ov1_pass",
                "overall_responsible_count",
                "overall_conformant_count",
                "overall_conformance_pct",
                "overall_pass",
            ]
        )
        .rename(
            {
                "los_threshold_used": "los_lowest_disconnect_threshold_used",
                "ov1_threshold_used": "ov1_lowest_disconnect_threshold_used",
                "los_responsible_count": "los_lowest_disconnect_responsible_count",
                "los_conformant_count": "los_lowest_disconnect_conformant_count",
                "los_conformance_pct": "los_lowest_disconnect_conformance_pct",
                "los_pass": "los_lowest_disconnect_pass",
                "ov1_responsible_count": "ov1_lowest_disconnect_responsible_count",
                "ov1_conformant_count": "ov1_lowest_disconnect_conformant_count",
                "ov1_conformance_pct": "ov1_lowest_disconnect_conformance_pct",
                "ov1_pass": "ov1_lowest_disconnect_pass",
                "overall_responsible_count": "overall_lowest_disconnect_responsible_count",
                "overall_conformant_count": "overall_lowest_disconnect_conformant_count",
                "overall_conformance_pct": "overall_lowest_disconnect_conformance_pct",
                "overall_pass": "overall_lowest_disconnect_pass",
            }
        )
    )
    return pl.concat(
        [
            calculated_conformance,
            disconnect_supported_conformance,
            lowest_disconnect_conformance,
        ],
        how="horizontal",
    )


def add_overall_conformance_category(site_conformance):
    """Classify local sites without changing any Phase B pass flags."""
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


def build_sola_site_conformance(results):
    site_conformance = results["site_conformance"]
    site_thresholds = results["site_thresholds"]
    if site_conformance.is_empty() and site_thresholds.is_empty():
        return pl.DataFrame(schema=LOCAL_SITE_CONFORMANCE_SCHEMA)
    if site_conformance.is_empty() or site_thresholds.is_empty():
        raise ValueError(
            "SolA conformance and threshold tables must contain the same sites."
        )

    combined_site_ids = site_conformance.select("site_id").join(
        site_thresholds.select("site_id"),
        on="site_id",
        how="inner",
        validate="1:1",
    )
    if (
        combined_site_ids.height != site_conformance.height
        or combined_site_ids.height != site_thresholds.height
    ):
        raise ValueError(
            "SolA conformance and threshold tables have different site IDs."
        )

    return (
        site_conformance.select(list(LOCAL_SITE_CONFORMANCE_SCHEMA))
        .cast(LOCAL_SITE_CONFORMANCE_SCHEMA, strict=False)
        .sort("site_id")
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


def build_local_conformance_final_table(site_conformance):
    """Summarize local categories using each case's own assessed sites."""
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


def build_method_conformance_final_table(site_conformance):
    calculated = (
        site_conformance.group_by("threshold_method", maintain_order=True)
        .agg(
            [
                pl.col("site_id").n_unique().alias("Eligible Sites After Filtering"),
                pl.col("overall_calculated_pass")
                .is_not_null()
                .sum()
                .alias("Sites Assessed"),
                pl.col("overall_calculated_pass")
                .is_null()
                .sum()
                .alias("Unassessed Sites"),
                pl.col("overall_calculated_pass")
                .eq(True)
                .fill_null(False)
                .sum()
                .alias("Conformant Sites"),
                pl.col("overall_calculated_pass")
                .eq(False)
                .fill_null(False)
                .sum()
                .alias("Non-Conformant Sites"),
            ]
        )
        .with_columns(pl.lit("calculated").alias("Case"))
    )
    disconnect_supported = (
        site_conformance.group_by("threshold_method", maintain_order=True)
        .agg(
            [
                pl.col("site_id").n_unique().alias("Eligible Sites After Filtering"),
                pl.col("overall_disconnect_supported_pass")
                .is_not_null()
                .sum()
                .alias("Sites Assessed"),
                pl.col("overall_disconnect_supported_pass")
                .is_null()
                .sum()
                .alias("Unassessed Sites"),
                pl.col("overall_disconnect_supported_pass")
                .eq(True)
                .fill_null(False)
                .sum()
                .alias("Conformant Sites"),
                pl.col("overall_disconnect_supported_pass")
                .eq(False)
                .fill_null(False)
                .sum()
                .alias("Non-Conformant Sites"),
            ]
        )
        .with_columns(pl.lit("disconnect_supported").alias("Case"))
    )
    lowest_disconnect = (
        site_conformance.group_by("threshold_method", maintain_order=True)
        .agg(
            [
                pl.col("site_id").n_unique().alias("Eligible Sites After Filtering"),
                pl.col("overall_lowest_disconnect_pass")
                .is_not_null()
                .sum()
                .alias("Sites Assessed"),
                pl.col("overall_lowest_disconnect_pass")
                .is_null()
                .sum()
                .alias("Unassessed Sites"),
                pl.col("overall_lowest_disconnect_pass")
                .eq(True)
                .fill_null(False)
                .sum()
                .alias("Conformant Sites"),
                pl.col("overall_lowest_disconnect_pass")
                .eq(False)
                .fill_null(False)
                .sum()
                .alias("Non-Conformant Sites"),
            ]
        )
        .with_columns(pl.lit("lowest_disconnect").alias("Case"))
    )
    final_table = (
        pl.concat([calculated, disconnect_supported, lowest_disconnect])
        .with_columns(
            (pl.col("Conformant Sites") / pl.col("Sites Assessed") * 100.0)
            .round(2)
            .alias("Conformance Percentage (% of Assessed)")
        )
        .rename({"threshold_method": "Method Used"})
        .select(
            [
                "Method Used",
                "Case",
                "Eligible Sites After Filtering",
                "Sites Assessed",
                "Unassessed Sites",
                "Conformant Sites",
                "Non-Conformant Sites",
                "Conformance Percentage (% of Assessed)",
            ]
        )
    )
    return final_table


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
