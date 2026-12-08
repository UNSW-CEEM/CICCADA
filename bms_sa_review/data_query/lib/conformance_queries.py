"""Athena queries for Volt-Watt and Volt-VAr conformance and curtailment."""

import pandas as pd
from analysis_contract import day_night_sql, flex_sql, years_sql

from bms_sa_review.shared.as4777_curves import vw_max_p_sql
from bms_sa_review.shared.ciccada_config import AS4777


def _concat(frames):
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_inventory(aq, config):
    frames = []
    for logical, table in config.tables.items():
        if logical not in {
            "structured_data",
            "all_uncurtailedpv",
            "conformance_voltvar",
            "conformance_voltwatt",
            "conformance_voltwattghi",
        }:
            continue
        frames.append(
            aq(
                f"""
            SELECT '{logical}' AS logical_name, '{table}' AS table_name,
                   count(*) AS n_rows, count(DISTINCT site_id) AS n_sites,
                   min(year) AS first_year, max(year) AS last_year
            FROM {table}
        """,
                database=config.database,
            )
        )
    return _concat(frames)


def fetch_stored_provenance(aq, config):
    specs = [
        (
            config.tables["structured_data"],
            "normalization_basis, voltage_aggregation, flex_selection",
        ),
        (
            config.tables["all_uncurtailedpv"],
            "normalization_basis, counterfactual_cap_basis",
        ),
        (
            config.tables["conformance_voltwatt"],
            "rating_basis, voltage_aggregation, flex_selection",
        ),
        (
            config.tables["conformance_voltwattghi"],
            "rating_basis, voltage_aggregation, flex_selection",
        ),
        (
            config.tables["conformance_voltvar"],
            "rating_basis, empirical_limit_basis, capability_profile, voltage_aggregation, flex_selection",
        ),
    ]
    frames = []
    for table, cols in specs:
        group = ", ".join(c.strip() for c in cols.split(","))
        frames.append(
            aq(
                f"""
            SELECT '{table}' AS table_name, {group}, count(*) AS n_rows
            FROM {table}
            GROUP BY {group}
        """,
                database=config.database,
            )
        )
    return _concat(frames)


def fetch_metadata(aq, config):
    """One row per site plus conflict counters; never fan out a result merge."""
    return aq(
        f"""
        SELECT site_id,
               max(state) AS state,
               max(dnsp_name) AS dnsp,
               max(manufacturer) AS oem,
               max(year(pv_install_date)) AS install_year,
               max(ac_capacity_kw) AS ac_capacity_kw,
               max(s_99) AS s_99,
               bool_or(coalesce(flex_export_detected, False)) AS flex_export_detected,
               count(DISTINCT state) AS n_state_values,
               count(DISTINCT dnsp_name) AS n_dnsp_values,
               count(DISTINCT manufacturer) AS n_oem_values,
               count(DISTINCT ac_capacity_kw) AS n_ac_capacity_values,
               count(DISTINCT s_99) AS n_s99_values
        FROM {config.metadata_table}
        WHERE is_pv = True AND {flex_sql(config.flex_selection)}
        GROUP BY site_id
    """,
        database=config.database,
    )


def fetch_population_funnel(aq, config):
    vw = config.tables["conformance_voltwatt"]
    ghi = config.tables["conformance_voltwattghi"]
    vv = config.tables["conformance_voltvar"]
    yw = years_sql(config.years)
    return aq(
        f"""
        WITH b AS (
            SELECT site_id,
                   sum(total_count) AS exposed,
                   sum(nonconformance_voltwatt_count) AS basic_nc
            FROM {vw} WHERE {yw} GROUP BY site_id
        ), g AS (
            SELECT site_id,
                   sum(total_count) AS exposed,
                   sum(assessable_count) AS response_supported,
                   sum(total_count - null_uncurtailed_P_count) AS counterfactual_present,
                   sum(null_uncurtailed_P_count) AS counterfactual_missing
            FROM {ghi} WHERE {yw} GROUP BY site_id
        ), v AS (
            SELECT site_id, sum(exposed_count) AS vv_exposed,
                   sum(total_count) AS vv_capability_assessable,
                   sum(curtailment_eligible_count) AS vv_symptom_intervals
            FROM {vv} WHERE {yw} GROUP BY site_id
        ), ids AS (
            SELECT site_id FROM b UNION SELECT site_id FROM g UNION SELECT site_id FROM v
        )
        SELECT
            count(*) AS sites_in_stage2,
            count_if(b.exposed > 0) AS vw_voltage_exposed_sites,
            count_if(g.counterfactual_present > 0) AS vw_counterfactual_present_sites,
            count_if(g.response_supported > 0) AS vw_response_supported_sites,
            count_if(g.counterfactual_missing > 0) AS vw_sites_with_missing_counterfactual,
            count_if(v.vv_exposed > 0) AS vv_voltage_exposed_sites,
            count_if(v.vv_capability_assessable > 0) AS vv_capability_assessable_sites,
            count_if(v.vv_symptom_intervals > 0) AS vv_apparent_limit_symptom_sites
        FROM ids
        LEFT JOIN b USING (site_id)
        LEFT JOIN g USING (site_id)
        LEFT JOIN v USING (site_id)
    """,
        database=config.database,
    )


def fetch_vw_site_year(aq, config):
    table = config.tables["conformance_voltwatt"]
    return aq(
        f"""
        SELECT site_id, year,
               sum(nonconformance_voltwatt_count) AS nonconf_count,
               sum(nonconformance_voltwatt_sum) AS nonconf_kw_sum,
               sum(total_count) AS exposed_count,
               sum(all_intervals_count) AS all_intervals_count
        FROM {table}
        WHERE {years_sql(config.years)}
          AND {day_night_sql(config.day_night)}
        GROUP BY site_id, year
    """,
        database=config.database,
    )


def table_columns(aq, config, table):
    """Column names of a Stage 2 table (metadata query, no data scanned)."""
    cols = aq(
        f"""
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = '{config.database.lower()}'
          AND table_name = '{table.lower()}'
    """,
        database=config.database,
    )
    return set(cols["column_name"].str.lower())


def fetch_vw_response_site_year(aq, config):
    """
    Volt-Watt GHI table per site-year. Feeds BOTH headline metrics:
      required response rate: nonconf_count / response_supported_count
        (assessable_count), minimum on response_required_count;
      non-conformance frequency: nonconf_count / all_intervals_count.
    response_required_count and nonconf_confirmed_count exist only in tables
    built after 5 Dec 2026; for older tables they come back as NULL.
    """
    table = config.tables["conformance_voltwattghi"]
    have = table_columns(aq, config, table)
    new_cols = ""
    for col, alias in (
        ("response_required_count", "response_required_count"),
        ("nonconformance_confirmed_count", "nonconf_confirmed_count"),
    ):
        new_cols += (
            f"sum({col}) AS {alias},\n               "
            if col in have
            else f"CAST(NULL AS BIGINT) AS {alias},\n               "
        )
    return aq(
        f"""
        SELECT site_id, year,
               {new_cols}sum(nonconformance_voltwattghi_count) AS nonconf_count,
               sum(nonconformance_voltwattghi_sum) AS nonconf_kw_sum,
               sum(curtailment_voltwattghi_count) AS curtailed_count,
               sum(curtailment_voltwattghi_sum) AS curtailed_kw_sum,
               sum(assessable_count) AS response_supported_count,
               sum(null_uncurtailed_P_count) AS missing_counterfactual_count,
               sum(total_count) AS exposed_count,
               sum(all_intervals_count) AS all_intervals_count
        FROM {table}
        WHERE {years_sql(config.years)}
          AND {day_night_sql(config.day_night)}
        GROUP BY site_id, year
    """,
        database=config.database,
    )


def fetch_vvar_site_year(aq, config):
    table = config.tables["conformance_voltvar"]
    return aq(
        f"""
        SELECT site_id, year,
               sum(Q_adverse_count) AS adverse,
               sum(Q_inactive_count) AS inactive,
               sum(Q_significant_shortfall_count) AS shortfall,
               sum(Q_near_conformant_count) AS near_conformant,
               sum(Q_major_surplus_count) AS surplus,
               sum(nonconformance_voltvar_count) AS any_outside_band_count,
               sum(curtailment_voltvar_count) AS curtailed_count,
               sum(curtailment_voltvar_sum) AS curtailed_kw_sum,
               sum(curtailment_eligible_count) AS symptom_count,
               sum(null_uncurtailed_P_count) AS symptom_missing_counterfactual_count,
               sum(exposed_count) AS voltage_exposed_count,
               sum(low_power_exposed_count) AS low_power_exposed_count,
               sum(total_count) AS capability_assessable_count,
               sum(all_intervals_count) AS all_intervals_count
        FROM {table}
        WHERE {years_sql(config.years)}
          AND {day_night_sql(config.day_night)}
        GROUP BY site_id, year
    """,
        database=config.database,
    )


def fetch_vvar_zone_counts(aq, config, tol=None, by=("site_id", "year")):
    """
    Volt-VAr zone x category counts summed per `by` (default site-year) from
    the Stage 2 zone table, at one tolerance: a fraction of the rating,
    default CONFORMANCE["TOL_DEFAULT"] (4%), or 0.0 for the literal reading.

    Columns match shared.vvar_metrics.zone_counts, with n_days_A counted here
    (distinct AEST dates with zone A intervals) and
    n_expected = AEST dates the site reports x intervals per day (x 1/2 when
    config.day_night is 'day' or 'night'), so coverage = completeness of the
    days reported. Feed to conformance_metrics.prepare_vvar_metrics.
    """
    from bms_sa_review.shared.ciccada_config import CONFORMANCE
    from bms_sa_review.shared.vvar_sql import zone_count_names

    tol = CONFORMANCE["TOL_DEFAULT"] if tol is None else float(tol)
    if tol not in tuple(CONFORMANCE["TOL_OPTIONS"]):
        raise ValueError(
            f"tol must be one of {CONFORMANCE['TOL_OPTIONS']}, got {tol!r}"
        )
    by = list(by)
    table = config.tables["conformance_voltvar_zones"]
    cols = zone_count_names(with_days=False) + [
        "n_missing_p",
        "n_missing_q",
        "n_missing_rating",
    ]
    sums = ",\n               ".join(f"sum({c}) AS {c}" for c in cols)
    per_day = 24 * 60 // CONFORMANCE["INTERVAL_MINUTES"]
    if config.day_night != "all":
        per_day //= 2  # 'day' is 06:00-17:59 AEST, half of the intervals
    date_key = "year * 10000 + month * 100 + day"
    keys = ", ".join(by)
    out = aq(
        f"""
        SELECT {keys},
               {sums},
               count(DISTINCT CASE WHEN n_A > 0 THEN {date_key} END) AS n_days_A,
               count(DISTINCT {date_key}) * {per_day} AS n_expected
        FROM {table}
        WHERE {years_sql(config.years)}
          AND {day_night_sql(config.day_night)}
          AND tol = {tol!r}
        GROUP BY {keys}
    """,
        database=config.database,
    )
    out["tol"] = tol
    if "all_tolerances" in table:  # rules recorded in the table
        rules = aq(
            f"SELECT DISTINCT p_tol_vvar, v_tol, zone_rule FROM {table} "
            f"WHERE {years_sql(config.years)} AND tol = {tol!r}",
            database=config.database,
        )
        if len(rules) != 1:
            raise ValueError(
                f"{table} mixes several rule sets: {rules.to_dict('records')}"
            )
        for col in ("p_tol_vvar", "v_tol", "zone_rule"):
            out[col] = rules[col].iloc[0]
    else:  # _v2: built without P or V tolerance, zones by voltage
        out["p_tol_vvar"] = 0.0
        out["v_tol"] = 0.0
        out["zone_rule"] = "voltage"
    return out


def fetch_vvar_site_days(aq, config, site_id, tol=None):
    """
    One site, one row per AEST date: zone counts from the Stage 2 zone table
    (n_A = zone A response required ... n_D), for picking a day to plot.
    Small query (the zone table only).
    """
    from bms_sa_review.shared.ciccada_config import CONFORMANCE

    tol = CONFORMANCE["TOL_DEFAULT"] if tol is None else float(tol)
    table = config.tables["conformance_voltvar_zones"]
    return aq(
        f"""
        SELECT year, month, day,
               sum(n_valid) AS n_valid, sum(n_A) AS n_A, sum(n_B) AS n_B,
               sum(n_C) AS n_C, sum(n_D) AS n_D
        FROM {table}
        WHERE site_id = {int(site_id)} AND tol = {tol!r}
          AND {years_sql(config.years)}
        GROUP BY year, month, day
        ORDER BY n_A DESC, n_valid DESC
    """,
        database=config.database,
    )


def fetch_monthly_fleet(aq, config, mechanism):
    if mechanism == "vw":
        table = config.tables["conformance_voltwatt"]
        nc, den = "nonconformance_voltwatt_count", "total_count"
    elif mechanism == "vw_response":
        table = config.tables["conformance_voltwattghi"]
        nc, den = "nonconformance_voltwattghi_count", "assessable_count"
    elif mechanism == "vvar":
        table = config.tables["conformance_voltvar"]
        nc = "Q_adverse_count + Q_inactive_count + Q_significant_shortfall_count"
        den = "total_count"
    else:
        raise ValueError("mechanism must be vw, vw_response, or vvar")
    return aq(
        f"""
        SELECT year, month,
               count(DISTINCT CASE WHEN {den} > 0 THEN site_id END) AS n_sites,
               sum({nc}) AS nonconf_count,
               sum({den}) AS denominator_count
        FROM {table}
        WHERE {years_sql(config.years)}
          AND {day_night_sql(config.day_night)}
        GROUP BY year, month ORDER BY year, month
    """,
        database=config.database,
    )


def fetch_vw_energy_site_year(aq, config):
    """Volt-Watt energy and population funnel on counterfactual-covered rows."""
    sd = config.tables["structured_data"]
    unc = config.tables["all_uncurtailedpv"]
    rating = config.rating_basis
    max_p = vw_max_p_sql("sd.V", f"sd.{rating}")
    tol = AS4777["TOL_FRAC"]
    return aq(
        f"""
        WITH joined AS (
            SELECT sd.site_id, year(sd.t_stamp + interval '10' hour) AS year,
                   sd.V,
                   sd.P_kw_norm * sd.normalization_capacity AS measured_p_kw,
                   u.uncurtailed_P,
                   ({max_p}) + {tol} * sd.{rating} AS permitted_p_kw
            FROM {sd} sd
            JOIN {unc} u ON sd.site_id = u.site_id AND sd.t_stamp = u.t_stamp
            WHERE {years_sql(config.years, "year(sd.t_stamp + interval '10' hour)")}
        ), scored AS (
            SELECT *,
                   CASE WHEN V > {AS4777['VW']['V1']}
                              AND uncurtailed_P > permitted_p_kw
                              AND measured_p_kw <= permitted_p_kw
                        THEN 1 ELSE 0 END AS curtailed,
                   CASE WHEN V > {AS4777['VW']['V1']}
                              AND uncurtailed_P > permitted_p_kw
                              AND measured_p_kw <= permitted_p_kw
                        THEN greatest(uncurtailed_P - measured_p_kw, 0)
                        ELSE 0 END AS lost_p_kw
            FROM joined
        )
        SELECT site_id, year,
               count(*) AS counterfactual_covered_count,
               count_if(V > {AS4777['VW']['V1']}) AS counterfactual_exposed_count,
               count_if(V > {AS4777['VW']['V1']} AND uncurtailed_P > permitted_p_kw)
                   AS response_opportunity_count,
               sum(curtailed) AS curtailed_count,
               sum(lost_p_kw) AS curtailed_kw_sum,
               sum(measured_p_kw) AS measured_kw_sum,
               sum(uncurtailed_P) AS potential_kw_sum,
               sum(CASE WHEN curtailed=1 THEN measured_p_kw ELSE 0 END)
                   AS curtailed_interval_measured_kw_sum,
               sum(CASE WHEN curtailed=1 THEN uncurtailed_P ELSE 0 END)
                   AS curtailed_interval_potential_kw_sum
        FROM scored GROUP BY site_id, year
    """,
        database=config.database,
    )


def fetch_vw_legacy_energy_site_year(aq, config):
    """
    Reproduce the legacy Volt-Watt energy denominator.

    Numerator:
        Identified Volt-Watt curtailed energy.

    Denominator:
        Measured generation over the GHI table's voltage-exposed population
        plus identified Volt-Watt loss.

    This matches the structure of the colleague's reported percentage.
    """
    table = config.tables["conformance_voltwattghi"]

    return aq(
        f"""
        SELECT
            site_id,
            year,

            sum(P_kW_sum)
                AS exposed_measured_kw_sum,

            sum(coalesce(curtailment_voltwattghi_sum, 0))
                AS curtailed_kw_sum,

            sum(coalesce(curtailment_voltwattghi_count, 0))
                AS curtailed_count,

            sum(total_count)
                AS exposed_count

        FROM {table}

        WHERE {years_sql(config.years)}
          AND {day_night_sql(config.day_night)}

        GROUP BY site_id, year
    """,
        database=config.database,
    )


def fetch_legacy_population_by_year(aq, config):
    basic = config.tables["conformance_voltwatt"]
    ghi = config.tables["conformance_voltwattghi"]
    return aq(
        f"""
        SELECT b.year,
               count(DISTINCT CASE WHEN b.exposed > 0 THEN b.site_id END) AS voltage_exposed_sites,
               count(DISTINCT CASE WHEN g.assessable > 0 THEN g.site_id END) AS review_corrected_sites,
               count(DISTINCT CASE WHEN g.counterfactual_present > 0 THEN g.site_id END) AS legacy_like_sites
        FROM (
            SELECT site_id, year, sum(total_count) AS exposed
            FROM {basic} WHERE {years_sql(config.years)} GROUP BY site_id, year
        ) b
        LEFT JOIN (
            SELECT site_id, year, sum(assessable_count) AS assessable,
                   sum(total_count - null_uncurtailed_P_count) AS counterfactual_present
            FROM {ghi} WHERE {years_sql(config.years)} GROUP BY site_id, year
        ) g ON b.site_id = g.site_id AND b.year = g.year
        GROUP BY b.year ORDER BY b.year
    """,
        database=config.database,
    )


def fetch_original_v2_membership(
    aq,
    config,
    original_basic="conformance_voltwatt",
    original_ghi="conformance_voltwattghi",
):
    new_basic = config.tables["conformance_voltwatt"]
    new_ghi = config.tables["conformance_voltwattghi"]
    return aq(
        f"""
        WITH cohorts AS (
            SELECT site_id, 'original_basic' AS cohort FROM {original_basic}
            UNION ALL SELECT site_id, 'original_ghi' FROM {original_ghi}
            UNION ALL SELECT site_id, 'v2_basic' FROM {new_basic}
            UNION ALL SELECT site_id, 'v2_ghi_response_supported' FROM {new_ghi}
                GROUP BY site_id HAVING sum(assessable_count) > 0
            UNION ALL SELECT site_id, 'v2_ghi_counterfactual_present' FROM {new_ghi}
                GROUP BY site_id HAVING sum(total_count-null_uncurtailed_P_count) > 0
        )
        SELECT cohort, count(DISTINCT site_id) AS n_sites
        FROM cohorts GROUP BY cohort ORDER BY cohort
    """,
        database=config.database,
    )


def fetch_legacy_vw_site(aq, config, legacy_table="conformance_voltwattghi"):
    """
    Fetch per-site totals from the LEGACY ``conformance_voltwattghi``
    table for reconciliation against the prior ARENA report.

    Column semantics in the legacy table:
      total_count = count(nonconformance_voltwattghi)  — NON-NULL scored
                    intervals, including NULL-counterfactual rows scored
                    via the ``uncurtailed_P IS NULL`` path.
      nonconformance_voltwattghi_count = sum(scored > 0)
      nonconformance_voltwattghi_sum   = sum(scored value) in kW
    """
    return aq(
        f"""
        SELECT site_id,
               SUM(nonconformance_voltwattghi_count) AS nc_count,
               SUM(nonconformance_voltwattghi_sum)   AS nc_kw_sum,
               SUM(total_count)                      AS total_count
        FROM {legacy_table}
        WHERE {years_sql(config.years)}
        GROUP BY site_id
    """,
        database=config.database,
    )
