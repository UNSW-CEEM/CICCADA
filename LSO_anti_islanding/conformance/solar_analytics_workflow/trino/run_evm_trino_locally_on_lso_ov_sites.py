# script good for plotting and saving plots locally
# and local csvs similar to sapn2022 workflow

# need the file lso_anti_islanding_conformance from trino
# make sure it is updated

import sys
from datetime import datetime
from pathlib import Path

import polars as pl

CONFORMANCE_DIR = Path(__file__).resolve().parents[2]
if str(CONFORMANCE_DIR) not in sys.path:
    sys.path.insert(0, str(CONFORMANCE_DIR))

from core.phase_a import SITE_LEVEL_VARIOUS_VOLTAGES_SCHEMA, run_phase_a_for_site
from core.phase_b import evaluate_conformance_for_day, run_phase_b_for_site
from core.site_day_signals import build_site_day_signals
from solar_analytics_workflow.config import (
    DAY_ANALYSIS_START,
    DAY_END,
    DAY_EXTRACTION_START,
    GENERATE_RECONNECTION_SUMMARY,
    GENERATE_SITE_PLOTS,
    LOCAL_TIMEZONE,
    MAX_DISCONNECT_EDGE_GAP_SECONDS,
    PLOT_NO_RESPONSIBLE_TIMESTAMP_DAYS,
    PRIMARY_PHASE_B_METHOD,
    SAVE_SITE_LEVEL_VARIOUS_VOLTAGES,
)
from solar_analytics_workflow.data_cleaning import (
    addLocalTStamp,
    addPolarityToPower,
    addValidVoltage,
    convertWToKw,
    deduplicateMeasurements,
)
from solar_analytics_workflow.plotting import (
    plot_site_conformance_day,
    plot_site_threshold_distribution,
)
from solar_analytics_workflow.preprocessing import STATE_TIMEZONES
from solar_analytics_workflow.rated_capacity import add_s_rated_capacity
from solar_analytics_workflow.reporting import (
    CLUSTER_TYPE_SCHEMA,
    SITE_CONFORMANCE_TIME_DISTRIBUTION_SCHEMA,
    SITE_CONFORMANCE_TOD_DISTRIBUTION_NAME,
    SITE_CONFORMANCE_TOD_DISTRIBUTION_SCHEMA,
    SITE_RECONNECTION_SUMMARY_NAME,
    SITE_RECONNECTION_SUMMARY_SCHEMA,
    add_overall_conformance_category,
    build_method_conformance_final_table,
    build_site_conformance_table,
    build_site_conformance_tod_distribution,
    build_site_reconnection_summary,
    write_site_reconnection_summary_csv,
)
from solar_analytics_workflow.reporting import (
    SITE_CONFORMANCE_SCHEMA as REPORTING_SITE_CONFORMANCE_SCHEMA,
)
from solar_analytics_workflow.site_day_filtering import (
    summarize_solar_analytics_day_eligibility,
)
from solar_analytics_workflow.site_preparation import (
    calculate_site_day_voltage_signals,
    extract_site_day,
    map_circuit_data_to_site,
    trim_site_day_analysis_window,
)
from solar_analytics_workflow.solar_paths import (
    TRINO_LIMITED_OUTPUT_DIR,
    TRINO_OUTPUT_DIR,
)
from solar_analytics_workflow.trino.trino_connection_local_to_s3 import (
    local_trino_engine,
    read_query_via_parquet,
)

CLEANED_DATA_SCHEMA = {
    "c_id": pl.Int64,
    "site_id": pl.Int64,
    "state": pl.Utf8,
    "timezone": pl.Utf8,
    "utc_tstamp": pl.Datetime("us", "UTC"),
    "local_tstamp": pl.Datetime("us"),
    "power": pl.Float64,
    "voltage": pl.Float64,
    "voltage_valid": pl.Float64,
}

SITE_CONFORMANCE_SCHEMA = {
    **REPORTING_SITE_CONFORMANCE_SCHEMA,
    "disconnect_supported_assessment_status": pl.Utf8,
    **CLUSTER_TYPE_SCHEMA,
    "overall_conformance_category": pl.Utf8,
}

LIMITED_OUTPUT_DIR = TRINO_LIMITED_OUTPUT_DIR
LIMITED_SITE_PLOT_DIR = LIMITED_OUTPUT_DIR / "overall_site_plots"
LIMITED_THRESHOLD_PLOT_DIR = LIMITED_OUTPUT_DIR / "threshold_distribution_plots"
LIMITED_SUMMARY_PATH = LIMITED_OUTPUT_DIR / "site_conformance.csv"
LIMITED_TIME_DISTRIBUTION_PATH = (
    LIMITED_OUTPUT_DIR / "site_conformance_time_distribution.csv"
)
LIMITED_TOD_DISTRIBUTION_PATH = (
    LIMITED_OUTPUT_DIR / SITE_CONFORMANCE_TOD_DISTRIBUTION_NAME
)
LIMITED_RECONNECTION_SUMMARY_PATH = LIMITED_OUTPUT_DIR / SITE_RECONNECTION_SUMMARY_NAME
LIMITED_COMPLETED_SITES_PATH = LIMITED_OUTPUT_DIR / "completed_sites.csv"
# need the file lso_anti_islanding_conformance from trino
# make sure it is updated
ASSESSMENT_SUMMARY_PATH = TRINO_OUTPUT_DIR / "solA_conformance_trino_summary.csv"
MAX_ASSESSED_SITES = 1500  # 1500


def _threshold_stats(phase_a_records, mechanism, voltage_column):
    """Return per-site Phase A threshold statistics for one mechanism."""
    return (
        phase_a_records.filter(
            (pl.col("mechanism") == mechanism) & pl.col(voltage_column).is_not_null()
        )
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


def _generate_threshold_distribution_plots(phase_a_record_frames):
    """Generate one cohort-level threshold distribution plot per mechanism."""
    if not phase_a_record_frames:
        print("No Phase A events; skipping threshold-distribution plots.")
        return

    phase_a_records = pl.concat(phase_a_record_frames, how="vertical")
    plot_specs = (
        (
            "LOS",
            "v10m_disc",
            "LOS Thresholds Across Limited Trino Sites — "
            "Min / Median / Max (Std on right)",
            "los_threshold_distribution.png",
        ),
        (
            "OV1",
            "vinst_disc",
            "OV1 Thresholds Across Limited Trino Sites — "
            "Min / Median / Max (Std on right)",
            "ov1_threshold_distribution.png",
        ),
    )
    for mechanism, voltage_column, title, filename in plot_specs:
        stats = _threshold_stats(
            phase_a_records,
            mechanism,
            voltage_column,
        )
        if stats.is_empty():
            print(
                f"No {mechanism} Phase A events; skipping {filename}.",
                flush=True,
            )
            continue
        plot_site_threshold_distribution(
            stats,
            title=title,
            save_path=LIMITED_THRESHOLD_PLOT_DIR / filename,
        )
        print(
            f"Saved {mechanism} threshold-distribution plot to "
            f"{LIMITED_THRESHOLD_PLOT_DIR / filename}",
            flush=True,
        )


def _iter_site_timeseries_batches(engine, selected_sites, circuit_data):
    """Yield one postcode-bucket/timezone batch at a time."""
    postcode_buckets = selected_sites.get_column("postcode_bucket").unique(
        maintain_order=True
    )

    for postcode_bucket in postcode_buckets:
        bucket_sites = selected_sites.filter(
            pl.col("postcode_bucket") == postcode_bucket
        )
        batch_timezones = bucket_sites.get_column("timezone").unique(
            maintain_order=True
        )

        for batch_timezone in batch_timezones:
            batch_sites = bucket_sites.filter(pl.col("timezone") == batch_timezone)
            batch_site_ids = batch_sites.get_column("site_id")
            batch_circuit_data = circuit_data.filter(
                pl.col("site_id").is_in(batch_site_ids.implode())
            )
            batch_circuit_ids = batch_circuit_data.get_column("c_id").unique(
                maintain_order=True
            )
            batch_postcodes = batch_sites.get_column("postcode").unique(
                maintain_order=True
            )

            circuit_ids = ", ".join(batch_circuit_ids.cast(pl.String).to_list())
            postcodes = ", ".join(
                batch_postcodes.cast(pl.Int64).cast(pl.String).to_list()
            )

            print(
                "Querying time series: "
                f"postcode_bucket={postcode_bucket} "
                f"timezone={batch_timezone} "
                f"sites={batch_sites.height}",
                flush=True,
            )

            batch_query = f"""
                SELECT
                    circuit_id,
                    t_stamp,
                    power,
                    voltage
                FROM iceberg.solar_analytics_iceberg.ts
                WHERE system.bucket(postcode, 16) = {int(postcode_bucket)}
                    AND postcode IN ({postcodes})
                    AND circuit_id IN ({circuit_ids})
                    AND is_pv = TRUE
                    AND year IN (2024, 2025)
                    AND CAST(
                        at_timezone(
                            with_timezone(t_stamp, 'UTC'),
                            '{batch_timezone}'
                        ) AS time
                    ) BETWEEN TIME '{DAY_EXTRACTION_START.isoformat()}'
                        AND TIME '{DAY_END.isoformat()}'
            """

            batch_timeseries_data = read_query_via_parquet(
                trino_engine=engine,
                query=batch_query,
            ).rename(
                {
                    "circuit_id": "c_id",
                    "t_stamp": "utc_tstamp",
                }
            )

            yield batch_sites, batch_circuit_data, batch_timeseries_data


def _clean_site_timeseries_data(site_timeseries_data, site_circuit_data, site):
    """Return one site's measurements in the standard cleaned-data schema."""
    cleaned_data = (
        site_timeseries_data.lazy()
        .filter(pl.col("utc_tstamp").is_not_null())
        .with_columns(
            [
                pl.col("c_id").cast(pl.Int64),
                pl.col("power").cast(pl.Float64, strict=False),
                pl.col("voltage").cast(pl.Float64, strict=False),
            ]
        )
    )

    cleaned_data = convertWToKw(cleaned_data)
    cleaned_data = deduplicateMeasurements(cleaned_data)
    cleaned_data = cleaned_data.with_columns(
        [
            pl.lit(site["site_id"]).cast(pl.Int64).alias("site_id"),
            pl.lit(site["state"]).cast(pl.Utf8).alias("state"),
            pl.lit(site["timezone"]).cast(pl.Utf8).alias("timezone"),
        ]
    )

    cleaned_data = addLocalTStamp(cleaned_data)
    cleaned_data = addValidVoltage(cleaned_data)
    cleaned_data = addPolarityToPower(cleaned_data, site_circuit_data)

    return cleaned_data.select(
        [
            pl.col(column).cast(dtype).alias(column)
            for column, dtype in CLEANED_DATA_SCHEMA.items()
        ]
    ).collect(engine="streaming")


# Select distinct site-level metadata from the eligible inverter cohort.
SITE_QUERY = """
SELECT DISTINCT
    m.site_id,
    m.state,
    m.postcode,
    system.bucket(CAST(m.postcode AS INTEGER), 16) AS postcode_bucket,
    m.ac_capacity_kw,
    m.s_99
FROM iceberg.solar_analytics_iceberg.meta_up23c AS m
WHERE m.inverter_count = 1
"""


# Keep one Trino connection open
LIMITED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if LIMITED_COMPLETED_SITES_PATH.exists():
    completed_sites = pl.read_csv(
        LIMITED_COMPLETED_SITES_PATH,
        schema_overrides={"site_id": pl.Int64},
    )
else:
    completed_sites = pl.DataFrame(schema={"site_id": pl.Int64})
    completed_sites.write_csv(LIMITED_COMPLETED_SITES_PATH)
completed_site_ids = completed_sites.get_column("site_id")

if LIMITED_SUMMARY_PATH.exists():
    site_conformance = pl.read_csv(
        LIMITED_SUMMARY_PATH,
        schema_overrides=SITE_CONFORMANCE_SCHEMA,
    ).filter(pl.col("site_id").is_in(completed_site_ids.implode()))
else:
    site_conformance = pl.DataFrame(schema=SITE_CONFORMANCE_SCHEMA)
site_conformance.write_csv(LIMITED_SUMMARY_PATH)
site_conformance_rows = site_conformance.to_dicts()

if LIMITED_TIME_DISTRIBUTION_PATH.exists():
    time_distribution = pl.read_csv(
        LIMITED_TIME_DISTRIBUTION_PATH,
        schema_overrides=SITE_CONFORMANCE_TIME_DISTRIBUTION_SCHEMA,
    ).filter(pl.col("site_id").is_in(completed_site_ids.implode()))
else:
    time_distribution = pl.DataFrame(schema=SITE_CONFORMANCE_TIME_DISTRIBUTION_SCHEMA)
time_distribution.write_csv(LIMITED_TIME_DISTRIBUTION_PATH)
site_conformance_time_distribution_rows = (
    [time_distribution] if not time_distribution.is_empty() else []
)

if LIMITED_TOD_DISTRIBUTION_PATH.exists():
    tod_distribution = pl.read_csv(
        LIMITED_TOD_DISTRIBUTION_PATH,
        schema_overrides=SITE_CONFORMANCE_TOD_DISTRIBUTION_SCHEMA,
    ).filter(pl.col("site_id").is_in(completed_site_ids.implode()))
else:
    tod_distribution = pl.DataFrame(schema=SITE_CONFORMANCE_TOD_DISTRIBUTION_SCHEMA)
tod_distribution.write_csv(LIMITED_TOD_DISTRIBUTION_PATH)
site_conformance_tod_distribution_rows = (
    [tod_distribution] if not tod_distribution.is_empty() else []
)

if GENERATE_RECONNECTION_SUMMARY:
    if LIMITED_RECONNECTION_SUMMARY_PATH.exists():
        # On resume, keep only completed sites. Delay lists are already CSV text.
        reconnection_summary = pl.read_csv(
            LIMITED_RECONNECTION_SUMMARY_PATH,
            schema_overrides={
                **SITE_RECONNECTION_SUMMARY_SCHEMA,
                "reconnection_times_seconds": pl.Utf8,
            },
        ).filter(pl.col("site_id").is_in(completed_site_ids.implode()))
        reconnection_summary.write_csv(LIMITED_RECONNECTION_SUMMARY_PATH)
    else:
        write_site_reconnection_summary_csv(
            pl.DataFrame(schema=SITE_RECONNECTION_SUMMARY_SCHEMA),
            LIMITED_RECONNECTION_SUMMARY_PATH,
        )

site_level_various_voltage_rows = []
if SAVE_SITE_LEVEL_VARIOUS_VOLTAGES:
    site_level_various_voltages_path = (
        LIMITED_OUTPUT_DIR / "site_level_various_voltages.csv"
    )
    if site_level_various_voltages_path.exists():
        site_level_various_voltages = pl.read_csv(
            site_level_various_voltages_path,
            schema_overrides=SITE_LEVEL_VARIOUS_VOLTAGES_SCHEMA,
        ).filter(pl.col("site_id").is_in(completed_site_ids.implode()))
    else:
        site_level_various_voltages = pl.DataFrame(
            schema=SITE_LEVEL_VARIOUS_VOLTAGES_SCHEMA
        )
    site_level_various_voltages.write_csv(site_level_various_voltages_path)
    if not site_level_various_voltages.is_empty():
        site_level_various_voltage_rows.append(site_level_various_voltages)

build_method_conformance_final_table(site_conformance).write_csv(
    LIMITED_OUTPUT_DIR / "site_conformance_final_table.csv",
)
phase_a_record_frames = []
assessed_site_ids = (
    pl.read_csv(
        ASSESSMENT_SUMMARY_PATH,
        schema_overrides={
            "site_id": pl.Int64,
            "overall_disconnect_supported_pass": pl.Boolean,
        },
    )
    .filter(pl.col("overall_disconnect_supported_pass").is_not_null())
    .select("site_id")
    .drop_nulls()
    .unique(maintain_order=True)
    .get_column("site_id")
)
print(f"Assessed sites in summary: {assessed_site_ids.len()}", flush=True)
print(f"Configured assessed-site cap: {MAX_ASSESSED_SITES}", flush=True)

with local_trino_engine(
    catalog="iceberg",
    schema="solar_analytics_iceberg",
) as engine:
    site_data = pl.read_database(query=SITE_QUERY, connection=engine)
    site_data = site_data.unique(
        subset=["site_id"],
        keep="first",
        maintain_order=True,
    )
    site_data = site_data.with_columns(
        [
            pl.col("site_id").cast(pl.Int64),
            pl.col("state").cast(pl.Utf8),
            pl.col("state")
            .replace_strict(STATE_TIMEZONES, default=LOCAL_TIMEZONE)
            .cast(pl.Utf8)
            .alias("timezone"),
        ]
    )
    site_data = add_s_rated_capacity(site_data)

    # Retrieve PV circuits linked to the single-inverter site cohort.
    circuit_query = """
        SELECT
            c.site_id,
            c.circuit_id,
            c.circuit_polarity
        FROM iceberg.solar_analytics_iceberg.circuits AS c
        INNER JOIN (
            SELECT DISTINCT site_id
            FROM iceberg.solar_analytics_iceberg.meta_up23c
            WHERE inverter_count = 1
        ) AS single_inverter_sites
            ON c.site_id = single_inverter_sites.site_id
        WHERE c.is_pv = TRUE
    """
    circuit_data = (
        pl.read_database(
            query=circuit_query,
            connection=engine,
        )
        .rename(
            {
                "circuit_id": "c_id",
                "circuit_polarity": "polarity",
            }
        )
        .with_columns(
            [
                pl.col("site_id").cast(pl.Int64),
                pl.col("c_id").cast(pl.Int64),
                pl.col("polarity").cast(pl.Float64, strict=False),
            ]
        )
    )

    pv_circuit_counts = circuit_data.group_by("site_id").agg(
        pl.col("c_id").n_unique().alias("pv_circuit_count")
    )
    eligible_site_ids = pv_circuit_counts.filter(
        pl.col("pv_circuit_count").is_between(1, 3)
    )["site_id"]
    selected_sites = site_data.filter(
        pl.col("site_id").is_in(eligible_site_ids.implode())
        & pl.col("site_id").is_in(assessed_site_ids.implode())
    ).sort("site_id")
    if MAX_ASSESSED_SITES is not None:
        selected_sites = selected_sites.head(MAX_ASSESSED_SITES)
    selected_cohort_size = selected_sites.height
    completed_selected_sites = selected_sites.filter(
        pl.col("site_id").is_in(completed_site_ids.implode())
    ).height
    selected_sites = selected_sites.filter(
        ~pl.col("site_id").is_in(completed_site_ids.implode())
    )
    print(f"Selected assessed cohort: {selected_cohort_size}", flush=True)
    print(f"Completed sites skipped: {completed_selected_sites}", flush=True)
    print(f"Sites remaining: {selected_sites.height}", flush=True)

    selected_site_ids = selected_sites.get_column("site_id")
    circuit_data = circuit_data.filter(
        pl.col("site_id").is_in(selected_site_ids.implode())
    )

    processed_sites = 0
    completed_phase_sites = 0
    for (
        batch_sites,
        batch_circuit_data,
        batch_timeseries_data,
    ) in _iter_site_timeseries_batches(
        engine,
        selected_sites,
        circuit_data,
    ):
        for site in batch_sites.iter_rows(named=True):
            site_circuit_data = batch_circuit_data.filter(
                pl.col("site_id") == site["site_id"]
            )
            site_circuit_ids = site_circuit_data.get_column("c_id").unique(
                maintain_order=True
            )
            site_timeseries_data = batch_timeseries_data.filter(
                pl.col("c_id").is_in(site_circuit_ids.implode())
            )

            if site_timeseries_data.is_empty():
                print(
                    f"No time-series data for site {site['site_id']}; skipping.",
                    flush=True,
                )
                continue

            site_timeseries_data = _clean_site_timeseries_data(
                site_timeseries_data,
                site_circuit_data,
                site,
            )
            if site_timeseries_data.is_empty():
                print(
                    f"No cleaned time-series data for site {site['site_id']}; "
                    "skipping.",
                    flush=True,
                )
                continue

            processed_sites += 1

            eligible_analysis_days = []
            local_dates = (
                site_timeseries_data.select(
                    pl.col("local_tstamp").dt.date().alias("local_date")
                )
                .drop_nulls()
                .unique()
                .sort("local_date")["local_date"]
                .to_list()
            )
            for local_date in local_dates:
                site_day_long = extract_site_day(
                    site_timeseries_data,
                    datetime.combine(local_date, DAY_EXTRACTION_START),
                    datetime.combine(local_date, DAY_END),
                )
                if site_day_long.is_empty():
                    continue
                prepared_day = calculate_site_day_voltage_signals(
                    map_circuit_data_to_site(
                        site_day_long,
                        site["site_id"],
                    ),
                    voltage_prefix="voltage_valid",
                )
                analysis_day = trim_site_day_analysis_window(
                    prepared_day,
                    DAY_ANALYSIS_START,
                    DAY_END,
                )
                eligibility = summarize_solar_analytics_day_eligibility(analysis_day)
                if eligibility["eligible"]:
                    eligible_analysis_days.append(
                        {
                            "analysis_date": local_date,
                            "analysis_frame": analysis_day,
                        }
                    )

            if not eligible_analysis_days:
                print(
                    f"No eligible days for site {site['site_id']}; skipping.",
                    flush=True,
                )
                continue

            s_rated = site["s_rated"]
            if s_rated is None:
                print(
                    f"No S_rated for site {site['site_id']}; skipping.",
                    flush=True,
                )
                continue

            prepared_site_days = [
                {
                    "analysis_date": day_info["analysis_date"],
                    "signal_frame": build_site_day_signals(
                        day_info["analysis_frame"], s_rated
                    ),
                }
                for day_info in eligible_analysis_days
            ]

            phase_a_result = run_phase_a_for_site(
                site["site_id"],
                prepared_site_days,
                s_rated,
                max_disconnect_edge_gap_seconds=MAX_DISCONNECT_EDGE_GAP_SECONDS,
                retain_edge_details=GENERATE_RECONNECTION_SUMMARY,
            )
            if SAVE_SITE_LEVEL_VARIOUS_VOLTAGES:
                site_level_various_voltage_rows.append(
                    phase_a_result["site_level_various_voltages"]
                )
            phase_b_calculated = run_phase_b_for_site(
                site["site_id"],
                prepared_site_days,
                site_thresholds=phase_a_result["site_thresholds"],
                threshold_method=PRIMARY_PHASE_B_METHOD,
                threshold_source="calculated",
                disconnect_support=False,
                tau=0.0,
            )
            phase_b_disconnect_supported = run_phase_b_for_site(
                site["site_id"],
                prepared_site_days,
                site_thresholds=phase_a_result["site_thresholds"],
                threshold_method=PRIMARY_PHASE_B_METHOD,
                threshold_source="calculated",
                disconnect_support=True,
                tau=0.0,
            )
            phase_b_lowest_disconnect = run_phase_b_for_site(
                site["site_id"],
                prepared_site_days,
                site_thresholds=phase_a_result["site_thresholds"],
                threshold_method=PRIMARY_PHASE_B_METHOD,
                threshold_source="lowest_disconnect",
                disconnect_support=False,
                tau=0.0,
            )

            site_conformance_frame = build_site_conformance_table(
                phase_b_calculated,
                phase_b_disconnect_supported,
                phase_b_lowest_disconnect,
            )
            site_conformance_frame = add_overall_conformance_category(
                site_conformance_frame
            )
            # Keep the Trino assessment status tied to the original Phase B pass flag.
            overall_pass = site_conformance_frame[
                "overall_disconnect_supported_pass"
            ].item()
            if overall_pass is None:
                assessment_status = "unassessed"
            elif overall_pass:
                assessment_status = "conformant"
            else:
                assessment_status = "non-conformant"
            site_conformance_frame = site_conformance_frame.with_columns(
                pl.lit(assessment_status).alias(
                    "disconnect_supported_assessment_status"
                )
            ).select(list(SITE_CONFORMANCE_SCHEMA))

            tod_distribution = build_site_conformance_tod_distribution(
                phase_b_disconnect_supported["site_conformance_timestamp_detail"]
            )
            site_conformance_tod_distribution_rows.append(tod_distribution)

            conformance = site_conformance_frame.row(0, named=True)
            if GENERATE_RECONNECTION_SUMMARY:
                site_reconnection_summary = build_site_reconnection_summary(
                    site["site_id"],
                    phase_a_result["site_day_edges"],
                    los_threshold=conformance["los_calculated_threshold_used"],
                    ov1_threshold=conformance["ov1_calculated_threshold_used"],
                )

            supported_pct = conformance["overall_disconnect_supported_conformance_pct"]
            pct_label = f"{supported_pct:.1f}%" if supported_pct is not None else "N/A"
            print(
                f"[{completed_phase_sites + 1}/{selected_sites.height}] "
                f"Completed conformance for site {site['site_id']}: "
                f"disconnect-supported={pct_label}, "
                f"pass={conformance['overall_disconnect_supported_pass']}, "
                f"category={conformance['overall_conformance_category']}",
                flush=True,
            )
            if (
                GENERATE_SITE_PLOTS
                and conformance["overall_disconnect_supported_pass"] is not None
            ):
                plot_folder = (
                    "conformant"
                    if conformance["overall_disconnect_supported_pass"] is True
                    else "non_conformant"
                )
                for day_info in prepared_site_days:
                    evaluated_day = evaluate_conformance_for_day(
                        day_info["signal_frame"],
                        los_threshold=conformance["los_calculated_threshold_used"],
                        ov1_threshold=conformance["ov1_calculated_threshold_used"],
                        disconnect_support=True,
                        los_lowest_disconnect_voltage=conformance[
                            "los_lowest_disconnect_voltage"
                        ],
                        ov1_lowest_disconnect_voltage=conformance[
                            "ov1_lowest_disconnect_voltage"
                        ],
                    )
                    plot_site_conformance_day(
                        evaluated_day,
                        site["site_id"],
                        day_info["analysis_date"],
                        p_rated=s_rated,
                        lso_threshold=conformance["los_calculated_threshold_used"],
                        ov1_threshold=conformance["ov1_calculated_threshold_used"],
                        los_lowest_disconnect_voltage=conformance[
                            "los_lowest_disconnect_threshold_used"
                        ],
                        ov1_lowest_disconnect_voltage=conformance[
                            "ov1_lowest_disconnect_threshold_used"
                        ],
                        overall_pass=conformance["overall_disconnect_supported_pass"],
                        plot_no_responsible_timestamp_days=(
                            PLOT_NO_RESPONSIBLE_TIMESTAMP_DAYS
                        ),
                        save_path=(
                            LIMITED_SITE_PLOT_DIR
                            / plot_folder
                            / f"Site_{site['site_id']}_Day_"
                            f"{day_info['analysis_date']}_{plot_folder}.png"
                        ),
                    )

            site_conformance_rows.append(conformance)

            calculated_distribution = phase_b_calculated["site_conformance"].select(
                [
                    "site_id",
                    "threshold_method",
                    pl.lit("calculated").alias("case"),
                    pl.col("overall_responsible_count").alias(
                        "eligible_timestamp_count"
                    ),
                    pl.col("overall_conformant_count").alias(
                        "conformant_timestamp_count"
                    ),
                    pl.lit(0, dtype=pl.Int64).alias(
                        "disconnect_support_timestamp_count"
                    ),
                    (
                        pl.col("overall_responsible_count")
                        - pl.col("overall_conformant_count")
                    ).alias("non_conformant_timestamp_count"),
                    pl.col("overall_conformance_pct").alias("conformant_pct"),
                    (100.0 - pl.col("overall_conformance_pct")).alias(
                        "non_conformant_pct"
                    ),
                    "disconnected_below_threshold_count",
                    "disconnected_unknown_voltage_count",
                ]
            )
            disconnect_supported_distribution = phase_b_disconnect_supported[
                "site_conformance"
            ].select(
                [
                    "site_id",
                    "threshold_method",
                    pl.lit("disconnect_supported").alias("case"),
                    pl.col("overall_disconnect_supported_responsible_count").alias(
                        "eligible_timestamp_count"
                    ),
                    pl.col("overall_disconnect_supported_conformant_count").alias(
                        "conformant_timestamp_count"
                    ),
                    (
                        pl.col("los_disconnect_support_added_count")
                        + pl.col("ov1_disconnect_support_added_count")
                    ).alias("disconnect_support_timestamp_count"),
                    (
                        pl.col("overall_disconnect_supported_responsible_count")
                        - pl.col("overall_disconnect_supported_conformant_count")
                    ).alias("non_conformant_timestamp_count"),
                    pl.col("overall_disconnect_supported_conformance_pct").alias(
                        "conformant_pct"
                    ),
                    (
                        100.0 - pl.col("overall_disconnect_supported_conformance_pct")
                    ).alias("non_conformant_pct"),
                    "disconnected_below_threshold_count",
                    "disconnected_unknown_voltage_count",
                ]
            )
            lowest_disconnect_distribution = phase_b_lowest_disconnect[
                "site_conformance"
            ].select(
                [
                    "site_id",
                    "threshold_method",
                    pl.lit("lowest_disconnect").alias("case"),
                    pl.col("overall_responsible_count").alias(
                        "eligible_timestamp_count"
                    ),
                    pl.col("overall_conformant_count").alias(
                        "conformant_timestamp_count"
                    ),
                    pl.lit(0, dtype=pl.Int64).alias(
                        "disconnect_support_timestamp_count"
                    ),
                    (
                        pl.col("overall_responsible_count")
                        - pl.col("overall_conformant_count")
                    ).alias("non_conformant_timestamp_count"),
                    pl.col("overall_conformance_pct").alias("conformant_pct"),
                    (100.0 - pl.col("overall_conformance_pct")).alias(
                        "non_conformant_pct"
                    ),
                    "disconnected_below_threshold_count",
                    "disconnected_unknown_voltage_count",
                ]
            )
            site_conformance_time_distribution_rows.extend(
                [
                    calculated_distribution,
                    disconnect_supported_distribution,
                    lowest_disconnect_distribution,
                ]
            )

            phase_a_records = phase_a_result["records"]
            if not phase_a_records.is_empty():
                phase_a_record_frames.append(phase_a_records)

            with LIMITED_SUMMARY_PATH.open("ab") as output_file:
                site_conformance_frame.write_csv(output_file, include_header=False)
            with LIMITED_TIME_DISTRIBUTION_PATH.open("ab") as output_file:
                pl.concat(
                    [
                        calculated_distribution,
                        disconnect_supported_distribution,
                        lowest_disconnect_distribution,
                    ],
                    how="vertical",
                ).write_csv(output_file, include_header=False)
            with LIMITED_TOD_DISTRIBUTION_PATH.open("ab") as output_file:
                tod_distribution.write_csv(output_file, include_header=False)
            site_conformance = pl.DataFrame(
                site_conformance_rows,
                schema=SITE_CONFORMANCE_SCHEMA,
            )
            build_method_conformance_final_table(site_conformance).write_csv(
                LIMITED_OUTPUT_DIR / "site_conformance_final_table.csv",
            )
            if SAVE_SITE_LEVEL_VARIOUS_VOLTAGES:
                with (LIMITED_OUTPUT_DIR / "site_level_various_voltages.csv").open(
                    "ab"
                ) as output_file:
                    phase_a_result["site_level_various_voltages"].write_csv(
                        output_file,
                        include_header=False,
                    )
            if GENERATE_RECONNECTION_SUMMARY:
                write_site_reconnection_summary_csv(
                    site_reconnection_summary,
                    LIMITED_RECONNECTION_SUMMARY_PATH,
                    append=True,
                )
            with LIMITED_COMPLETED_SITES_PATH.open("ab") as output_file:
                pl.DataFrame(
                    {"site_id": [site["site_id"]]},
                    schema={"site_id": pl.Int64},
                ).write_csv(output_file, include_header=False)

            completed_phase_sites += 1
            del site_timeseries_data

site_conformance = pl.DataFrame(
    site_conformance_rows,
    schema=SITE_CONFORMANCE_SCHEMA,
)
if not site_conformance.is_empty():
    site_conformance = site_conformance.sort("site_id")
site_conformance.write_csv(LIMITED_SUMMARY_PATH)
print(f"Saved limited site conformance to {LIMITED_SUMMARY_PATH}")
time_distribution = (
    pl.concat(site_conformance_time_distribution_rows, how="vertical")
    if site_conformance_time_distribution_rows
    else pl.DataFrame(schema=SITE_CONFORMANCE_TIME_DISTRIBUTION_SCHEMA)
)
time_distribution.write_csv(LIMITED_TIME_DISTRIBUTION_PATH)
tod_distribution = (
    pl.concat(site_conformance_tod_distribution_rows, how="vertical")
    if site_conformance_tod_distribution_rows
    else pl.DataFrame(schema=SITE_CONFORMANCE_TOD_DISTRIBUTION_SCHEMA)
)
if not tod_distribution.is_empty():
    tod_distribution = tod_distribution.sort(["site_id", "time_of_day_bin"])
tod_distribution.write_csv(LIMITED_TOD_DISTRIBUTION_PATH)
site_conformance_final_table = build_method_conformance_final_table(site_conformance)
site_conformance_final_table.write_csv(
    LIMITED_OUTPUT_DIR / "site_conformance_final_table.csv",
)
if SAVE_SITE_LEVEL_VARIOUS_VOLTAGES:
    site_level_various_voltages = (
        pl.concat(site_level_various_voltage_rows, how="vertical")
        if site_level_various_voltage_rows
        else pl.DataFrame(schema=SITE_LEVEL_VARIOUS_VOLTAGES_SCHEMA)
    )
    site_level_various_voltages.write_csv(
        LIMITED_OUTPUT_DIR / "site_level_various_voltages.csv"
    )

_generate_threshold_distribution_plots(phase_a_record_frames)

print(f"Selected cohort: {selected_cohort_size}")
print(f"Previously completed sites skipped: {completed_selected_sites}")
print(f"Sites attempted in this run: {selected_sites.height}")
print(f"Selected PV circuits: {circuit_data['c_id'].n_unique()}")
print(f"Sites processed through conformance: {processed_sites}")
print(f"Sites completing Phase A and Phase B: {completed_phase_sites}")
