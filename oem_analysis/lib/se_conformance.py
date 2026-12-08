"""
Volt-VAr and Volt-Watt conformance scoring.
===========================================
The AS/NZS 4777.2 curves themselves are NOT reimplemented here.
Every normative expression comes from ``bms_sa_review.shared.as4777_curves`` -- ``vvar_required_q_sql``,
``q_conformance_floor_absorbing_sql``, ``q_impact_nearest_edge_sql``,
``vw_max_p_sql``, ``tol_kw_sql`` -- and runs unchanged in DuckDB.

Volt-VAr metrics (conformance rework)
-------------------------------------
``voltvar_zone_counts`` / ``voltvar_metrics`` give the shared zones, categories, three metrics and site tags (bms_sa_review/shared).
The functions below that (``voltvar_site_day`` and the measures) are the legacy path,
kept for back-comparison.
See the DATA LIMITATION note above voltvar_zone_counts.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from oem_analysis.config import se_config as C
from oem_analysis.lib import se_contract as contract
from oem_analysis.lib import se_params

C.bootstrap_sys_path()
from bms_sa_review.shared.as4777_curves import (  # noqa: E402
    q_cap_absorbing_sql,
    q_conformance_floor_absorbing_sql,
    q_impact_nearest_edge_sql,
    tol_kw_sql,
    vvar_required_q_sql,
    vw_max_p_sql,
)

__all__ = [
    "voltvar_zone_counts",
    "voltvar_metrics",
    "voltvar_interval_sql",
    "legacy_voltvar_interval_sql",
    "voltvar_site_day",
    "voltvar_summary",
    "voltvar_measures",
    "site_verdict_measures",
    "VERDICT_MEASURES",
    "DENOMINATOR_CONVENTIONS",
    "denominator_comparison",
    "denominator_note",
    "joint_site_verdicts",
    "joint_conformance_summary",
    "joint_breakdown",
    "joint_independence",
    "JOINT_CLASSES",
    "MEASURES",
    "voltvar_site_verdicts",
    "voltvar_impact_distribution",
    "voltwatt_site_day",
    "voltwatt_summary",
    "voltwatt_site_verdicts",
    "voltwatt_verdict_measures",
    "voltwatt_ghi_site_day",
    "voltwatt_ghi_summary",
    "voltwatt_ghi_site_verdicts",
    "VW_VERDICT_MEASURES",
    "conformance_funnel",
    "enrich_site_day",
    "voltvar_site_table",
    "voltwatt_site_table",
    "voltvar_breakdown",
    "voltwatt_breakdown",
    "CAPACITY_BANDS",
    "CAPACITY_LABELS",
]

_A = C.as4777()
_QIMP = _A["QIMP"]
CAPABILITY_PROFILES = ("review_corrected", "hossein_m3")

# Interval categories (distance-to-band buckets), in order. Built from the shared
# categories (as4777_curves.vvar_category) by voltvar_interval_sql.
Q_CATEGORY_SOURCE = {
    "Q_adverse": "adverse",  # wrong direction
    "Q_inactive": "inactive",  # no response
    "Q_significant_shortfall": "significant_shortfall",  # responded, well short
    "Q_near_conformant": "near_conformant",  # just short of the band
    "Q_major_surplus": "over_response",  # beyond the curve + tolerances
    "Q_deadband_violation": "voltage_deadband_violation",  # no response required, |Q| > tol
}
Q_CATEGORIES = tuple(Q_CATEGORY_SOURCE)

# reduced non-conformance = adverse + inactive + significant shortfall.
REDUCED_NONCONF = ("Q_adverse", "Q_inactive", "Q_significant_shortfall")

# ═══════════════════════════════════════════════════════════════════════════
# VOLT-VAR
# ═══════════════════════════════════════════════════════════════════════════


def voltvar_interval_sql(
    config, params, capability_profile: str = "review_corrected"
) -> str:
    """
    Interval-level Volt-VAr scoring under the AGREED RULES, as a SQL relation.

    One timestamp at a time, with the shared rules (bms_sa_review.shared:
    as4777_curves / vvar_sql, the same SQL Solar Analytics uses):
      * accepted band = [min(curve, Figure 2.1 capability at P - P tol) - Q tol,
        curve + Q tol], with the curve read over V +/- V tol (smallest response
        for the lower edge, largest for the upper edge); no relaxation above 80% P;
      * zone A (response required) only when the band excludes zero; zones by
        |P| - P tol (sufficient power = 20% of the rating);
      * category: pass / adverse / inactive / significant_shortfall /
        near_conformant / over_response / voltage_deadband_violation.
    Tolerances: config.tolerance_fraction (Q), config.p_tol_vvar_fraction (P),
    config.v_tol_fraction (V); zone rule from ciccada_config.

    The output keeps the columns every downstream function reads:
    ``capability_assessable`` (the REQUIRED RESPONSE RATE population: every
    zone A timestamp plus failing zone C timestamps; historical name kept),
    ``zone_A`` and ``freq_fail`` (NON-CONFORMANCE FREQUENCY failures, any zone),
    ``Q_min_final`` / ``Q_max_final`` (the band), ``Q_impact``, and the
    distance-to-band buckets in Q_CATEGORIES (Q_major_surplus = over-response,
    Q_deadband_violation = outside 0 +/- Q tol where no response is required).
    ``exposed`` = a response is required (zone A) or the voltage is outside
    220-240 V at low power (zone C). Also ``zone`` and ``category``.

    The Milestone #3 capability profile (the second entry of
    CAPABILITY_PROFILES) returns the Milestone #3 reading
    (legacy_voltvar_interval_sql), for reconciliation only.
    """
    if capability_profile not in CAPABILITY_PROFILES:
        raise ValueError(f"capability_profile must be one of {CAPABILITY_PROFILES}")
    if capability_profile == CAPABILITY_PROFILES[1]:  # the Milestone #3 profile
        return legacy_voltvar_interval_sql(config, params, capability_profile)

    from bms_sa_review.shared.as4777_curves import vvar_category_sql
    from bms_sa_review.shared.ciccada_config import CONFORMANCE
    from bms_sa_review.shared.vvar_metrics import (
        failure_categories,
        frequency_failure_categories,
    )
    from bms_sa_review.shared.vvar_sql import vvar_sql_columns

    fdef = CONFORMANCE["FAILURE_DEFINITION_DEFAULT"]
    reduced = ", ".join(f"'{c}'" for c in failure_categories(fdef))
    freq = ", ".join(
        f"'{c}'"
        for c in frequency_failure_categories(
            fdef, CONFORMANCE["FREQUENCY_FAILURE_DEFINITION"]
        )
    )

    config = config.validate()
    params = params.validate()

    rating = contract.capacity_column(config.rating_basis)
    empirical = contract.capacity_column(config.empirical_limit_basis)
    v = contract.voltage_sql(config.voltage_aggregation, "i")
    q = contract.q_expr(config, "i")

    cols = vvar_sql_columns(
        "V",
        "P_kW",
        "Q_kvar",
        "rating_capacity",
        config.tolerance_fraction,
        config.p_tol_vvar_fraction,
        config.v_tol_fraction,
        CONFORMANCE["ZONE_RULE"],
    )
    category = vvar_category_sql("Q_kvar", "q_req", "q_lo", "q_hi")
    q_impact = q_impact_nearest_edge_sql(
        "Q_kvar", "Q_min_final", "Q_max_final", "capability_assessable"
    )
    dist = "least(abs(Q_kvar - Q_min_final), abs(Q_kvar - Q_max_final))"

    def bucket(name: str, cat: str) -> str:
        return (
            f"CASE WHEN capability_assessable = 1 AND category = '{cat}' "
            f"THEN {dist} ELSE 0 END AS {name}"
        )

    buckets = ",\n            ".join(
        bucket(name, cat) for name, cat in Q_CATEGORY_SOURCE.items()
    )

    return f"""
    WITH data AS (
        SELECT i.site_alias,
               i.ts_aest,
               i.P_kW,
               -- Oriented per config.reactive_orientation, never read raw.
               {q}                          AS Q_kvar,
               {v}                          AS V,
               {rating}                     AS rating_capacity,
               {empirical}                  AS empirical_limit,
               i.derating_active,
               s.is_three_phase,
               s.state
        FROM se_interval i
        {contract.cohort_join_sql('i')}
        WHERE {contract.cohort_where_sql(config)}
          AND i.P_kW IS NOT NULL
          AND i.Q_kvar IS NOT NULL
          AND {v} IS NOT NULL
    ),
    banded AS (
        SELECT *, {cols} FROM data
    ),
    categorised AS (
        SELECT *,
               {category} AS category,
               q_req AS Q_voltvar_req
        FROM banded
    ),
    counted AS (
        SELECT *,
               -- REQUIRED RESPONSE RATE population: every zone A timestamp
               -- (a response is required whatever the measurement errors) plus
               -- zone C timestamps that fail (low power, wrong direction or
               -- over-response). Kept under the historical column name.
               CASE WHEN zone = 'A' OR (zone = 'C' AND category IN ({reduced}))
                    THEN 1 ELSE 0 END AS capability_assessable,
               CASE WHEN zone = 'A' THEN 1 ELSE 0 END AS zone_A,
               -- NON-CONFORMANCE FREQUENCY failure (any zone, day or night)
               CASE WHEN category IN ({freq}) THEN 1 ELSE 0 END AS freq_fail,
               q_req AS Q_voltvar,
               q_lo  AS Q_min_final,
               q_hi  AS Q_max_final
        FROM categorised
    ),
    q_impact AS (
        SELECT *, ({q_impact}) AS Q_impact FROM counted
    ),
    classified AS (
        SELECT
            site_alias, ts_aest, P_kW, Q_kvar, V, is_three_phase, state,
            rating_capacity, empirical_limit, derating_active,
            capability_assessable, zone_A, freq_fail, zone, category, Q_voltvar,
            Q_impact, Q_min_final, Q_max_final,
            {buckets},
            -- Apparent-limit symptom (Method A seed): a PHYSICAL test on measured
            -- values, driven by the empirical limit, in the band where Volt-VAr
            -- acts alone.
            CASE WHEN V > {params.v_low} AND V <= {params.v_high}
                  AND Q_kvar < 0
                  AND sqrt(power(Q_kvar, 2) + power(P_kW, 2)) >= empirical_limit
                 THEN 1 ELSE 0 END AS curtailment_eligible,
            CASE WHEN zone IN ('A', 'C') THEN 1 ELSE 0 END AS exposed
        FROM q_impact
    )
    SELECT * FROM classified
    """


def legacy_voltvar_interval_sql(
    config, params, capability_profile: str = "review_corrected"
) -> str:
    """
    LEGACY (pre-rework) interval-level Volt-VAr scoring, as a SQL relation:
    curve +/- Q tol at the measured V, old Figure 2.1 clamp, Q_impact buckets.
    Kept to reproduce the APSRC numbers; voltvar_interval_sql is the default.

    Mirrors the CTE chain of ``build_conformance_voltvar.build_sql``:
    ``required_q`` -> ``tol_band`` -> ``clamped`` -> ``q_impact`` -> ``classified``.

    ``capability_profile``:
      * ``review_corrected`` -- reactive-power priority above 0.8 S, and intervals
        below 0.2 S are marked unassessable rather than scored.
      * ``hossein_m3`` -- the Milestone 3 behaviour, which uses the shrinking
        fixed-P circle above 0.8 S and assesses every interval. Kept for reconciliation.
    """
    if capability_profile not in CAPABILITY_PROFILES:
        raise ValueError(f"capability_profile must be one of {CAPABILITY_PROFILES}")

    config = config.validate()
    params = params.validate()

    rating = contract.capacity_column(config.rating_basis)
    empirical = contract.capacity_column(config.empirical_limit_basis)
    v = contract.voltage_sql(config.voltage_aggregation, "i")
    q = contract.q_expr(config, "i")

    q_required = vvar_required_q_sql("V", "rating_capacity")
    tol = tol_kw_sql("rating_capacity", config.tolerance_fraction)

    if capability_profile == "review_corrected":
        q_cap = q_conformance_floor_absorbing_sql("P_kW", "rating_capacity")
        assessable = (
            f"CASE WHEN abs(P_kW) >= {_A['QCAP']['P_MIN']} * rating_capacity "
            "THEN 1 ELSE 0 END"
        )
    else:
        q_cap = q_cap_absorbing_sql("P_kW", "rating_capacity")
        assessable = "1"

    q_impact = q_impact_nearest_edge_sql(
        "Q_kvar", "Q_min_final", "Q_max_final", "capability_assessable"
    )
    dist = "least(abs(Q_kvar - Q_min_final), abs(Q_kvar - Q_max_final))"
    out_of_band = "(Q_kvar < Q_min_final OR Q_kvar > Q_max_final)"

    def bucket(name: str, condition: str) -> str:
        return (
            f"CASE WHEN capability_assessable = 1 AND {out_of_band} AND {condition} "
            f"THEN {dist} ELSE 0 END AS {name}"
        )

    buckets = ",\n            ".join(
        [
            bucket("Q_adverse", f"Q_impact < {_QIMP['thr1']}"),
            bucket(
                "Q_inactive",
                f"Q_impact >= {_QIMP['thr1']} AND Q_impact <= {_QIMP['thr2']}",
            ),
            bucket(
                "Q_significant_shortfall",
                f"Q_impact > {_QIMP['thr2']} AND Q_impact < {_QIMP['thr3']}",
            ),
            bucket(
                "Q_near_conformant",
                f"Q_impact >= {_QIMP['thr3']} AND Q_impact <= {_QIMP['thr4']}",
            ),
            bucket("Q_major_surplus", f"Q_impact > {_QIMP['thr4']}"),
            "0.0 AS Q_deadband_violation",  # not a separate class in the legacy band
        ]
    )

    return f"""
    WITH data AS (
        SELECT i.site_alias,
               i.ts_aest,
               i.P_kW,
               -- Oriented per config.reactive_orientation, never read raw. The
               -- store holds OEM's own sign; the analysis decides what to
               -- do with it, and that decision is in the manifest.
               {q}                          AS Q_kvar,
               {v}                          AS V,
               {rating}                     AS rating_capacity,
               {empirical}                  AS empirical_limit,
               i.derating_active,
               s.is_three_phase,
               s.state
        FROM se_interval i
        {contract.cohort_join_sql('i')}
        WHERE {contract.cohort_where_sql(config)}
          AND i.P_kW IS NOT NULL
          AND i.Q_kvar IS NOT NULL
          AND {v} IS NOT NULL
    ),
    required_q AS (
        SELECT *,
               ({q_required})   AS Q_voltvar,
               ({q_cap})        AS Q_cap_absorbing,
               ({assessable})   AS capability_assessable
        FROM data
    ),
    tol_band AS (
        SELECT *,
               -Q_cap_absorbing        AS Q_cap_supplying,
               Q_voltvar + {tol}       AS Q_voltvar_max,
               Q_voltvar - {tol}       AS Q_voltvar_min
        FROM required_q
    ),
    clamped AS (
        SELECT *,
               CASE WHEN Q_voltvar_max < 0
                    THEN greatest(Q_voltvar_max, Q_cap_absorbing + {tol})
                    ELSE Q_voltvar_max END AS Q_max_final,
               CASE WHEN Q_voltvar_min > 0
                    THEN least(Q_voltvar_min, Q_cap_supplying - {tol})
                    ELSE Q_voltvar_min END AS Q_min_final
        FROM tol_band
    ),
    q_impact AS (
        SELECT *, ({q_impact}) AS Q_impact FROM clamped
    ),
    classified AS (
        SELECT
            site_alias, ts_aest, P_kW, Q_kvar, V, is_three_phase, state,
            rating_capacity, empirical_limit, derating_active,
            capability_assessable, Q_impact, Q_min_final, Q_max_final,
            capability_assessable AS zone_A, 0 AS freq_fail,
            {buckets},
            -- Apparent-limit symptom (Method A seed). Deliberately driven by the
            -- empirical limit, not the rating basis, and confined to the band
            -- where Volt-VAr acts alone.
            CASE WHEN V > {params.v_low} AND V <= {params.v_high}
                  AND Q_kvar < 0
                  AND sqrt(power(Q_kvar, 2) + power(P_kW, 2)) >= empirical_limit
                 THEN 1 ELSE 0 END AS curtailment_eligible,
            CASE WHEN V > {_A['VVAR']['V3']} THEN 1 ELSE 0 END AS exposed
        FROM q_impact
    )
    SELECT * FROM classified
    """


def voltvar_site_day(
    con: duckdb.DuckDBPyConnection,
    config=None,
    params=None,
    capability_profile: str = "review_corrected",
) -> pd.DataFrame:
    """
    Aggregate Volt-VAr scoring to one row per (site, AEST date).
    """
    config = (config or se_params.CONFIG).validate()
    params = (params or se_params.PARAMS).validate()

    sums = ",\n               ".join(f"sum({c}) AS {c}_sum" for c in Q_CATEGORIES)
    counts = ",\n               ".join(
        f"count(*) FILTER (WHERE {c} > 0) AS {c}_count" for c in Q_CATEGORIES
    )
    # Per-unit shortfall: the same kvar distance divided by the site's rating, so
    # a 5 kVA and a 10 kVA site contribute on the same scale.
    pu_sums = ",\n               ".join(
        f"sum({c} / nullif(rating_capacity, 0)) AS {c}_pu_sum" for c in Q_CATEGORIES
    )

    return con.execute(
        f"""
        WITH scored AS ({voltvar_interval_sql(config, params, capability_profile)})
        SELECT site_alias,
               any_value(is_three_phase)                    AS is_three_phase,
               any_value(state)                             AS state,
               CAST(ts_aest AS DATE)                        AS day_aest,
               count(*)                                     AS all_intervals_count,
               sum(exposed)                                 AS exposed_count,
               sum(capability_assessable)                   AS total_count,
               sum(zone_A)                                  AS zone_a_count,
               sum(freq_fail)                               AS freq_fail_count,
               -- capability_assessable is NOT gated on exposed (Q buckets score
               -- against the full assessable population, by design see
               -- total_count's other uses). This column is the AND of the two,
               -- for the one place that actually needs a nested funnel/rate:
               -- "of the exposed population, how much was assessable" must not
               -- divide by a total_count that includes non-exposed intervals.
               sum(capability_assessable) FILTER (WHERE exposed = 1)
                                                             AS assessable_exposed_count,
               {sums},
               {counts},
               {pu_sums},
               any_value(rating_capacity)                   AS rating_kva,
               sum(curtailment_eligible)                    AS curtailment_eligible_count,
               count(*) FILTER (WHERE derating_active)      AS derating_count,
               '{config.rating_basis}'                      AS rating_basis,
               '{capability_profile}'                       AS capability_profile
        FROM scored
        GROUP BY site_alias, CAST(ts_aest AS DATE)
        """
    ).df()


# ═══════════════════════════════════════════════════════════════════════════
# VOLT-VAR: SHARED ZONES, CATEGORIES AND METRICS
# ═══════════════════════════════════════════════════════════════════════════
#
# Same rules and metrics as Solar Analytics (bms_sa_review/shared: as4777_curves, # vvar_sql, vvar_metrics).
# The OEM conventions are applied unchanged:
# Q orientation (config.reactive_orientation),
# voltage aggregation,
# s_99 rating,
# cohort filters.
#############################################################################
# DATA LIMITATION (read before comparing with Solar Analytics):
# OEM telemetry often stops when the inverter sleeps.
# The median site reports about half of the day's intervals, almost none at
# night (roughly 20:00 to 05:00 AEST); only a small share of sites report
# most nights.
#
# So the non-conformance frequency and the voltage exposure are taken over
# (mostly daylight) reported intervals: both read HIGHER than they would with
# night data, and night failures (e.g. voltage deadband offsets) are not seen.
# The required response rate and the legacy conformance rate use daytime intervals anyway and are not affected.
# `coverage` (= valid / calendar intervals) is reported for every site-month so the limitation stays visible.


def voltvar_zone_counts(
    con: duckdb.DuckDBPyConnection,
    config=None,
    tol: float | None = None,
) -> pd.DataFrame:
    """
    Per (site, month): Volt-VAr interval counts per zone x category, with the
    same column names as bms_sa_review.shared.vvar_metrics.zone_counts, so
    ``vvar_metrics.conformance_metrics(counts)`` gives all three metrics and the
    site tags. Also n_missing_*, n_expected (calendar days x 288), state,
    is_three_phase, tol, p_tol_vvar, v_tol.

    tol: fraction of the rating basis (default config.tolerance_fraction, 4%;
    0.0 for the literal reading). P and V tolerances come from
    config.p_tol_vvar_fraction and config.v_tol_fraction.
    """
    from bms_sa_review.shared.ciccada_config import CONFORMANCE
    from bms_sa_review.shared.vvar_sql import (
        vvar_sql_categories,
        vvar_sql_columns,
        zone_count_sql,
    )

    config = config.validate() if config else se_params.CONFIG.validate()
    tol = config.tolerance_fraction if tol is None else tol
    p_tol_vvar = config.p_tol_vvar_fraction
    v_tol = config.v_tol_fraction
    if config.tolerance_basis != config.rating_basis:
        raise ValueError(
            "voltvar_zone_counts takes the tolerance as a fraction of the rating "
            f"basis; got tolerance_basis={config.tolerance_basis!r}, "
            f"rating_basis={config.rating_basis!r}"
        )
    v_lo, v_hi = CONFORMANCE["VALID_V_OPEN"]
    rating = contract.capacity_column(config.rating_basis)
    v = contract.voltage_sql(config.voltage_aggregation, "i")
    q = contract.q_expr(config, "i")

    sql = f"""
    WITH data AS (
        SELECT i.site_alias,
               i.dt_month                      AS month,
               CAST(i.ts_aest AS DATE)         AS day,
               i.P_kW                          AS P,
               {q}                             AS Q,
               {v}                             AS V,
               {rating}                        AS S,
               s.is_three_phase,
               s.state
        FROM se_interval i
        {contract.cohort_join_sql('i')}
        WHERE {contract.cohort_where_sql(config)}
    ),
    flagged AS (
        SELECT *,
               (P IS NOT NULL AND Q IS NOT NULL AND V > {v_lo} AND V < {v_hi}
                AND S > 0) AS valid
        FROM data
    ),
    a AS (SELECT *, {vvar_sql_columns('V', 'P', 'Q', 'S', tol, p_tol_vvar, v_tol)} FROM flagged),
    b AS (SELECT *, {vvar_sql_categories('Q', 'S', tol)} FROM a)
    SELECT site_alias, month,
           any_value(state)                AS state,
           any_value(is_three_phase)       AS is_three_phase,
           {zone_count_sql('valid', 'day')},
           count(*) FILTER (WHERE V IS NULL)                         AS n_missing_v,
           count(*) FILTER (WHERE V IS NOT NULL AND NOT (V > {v_lo} AND V < {v_hi}))
                                                                     AS n_v_out_of_range,
           count(*) FILTER (WHERE P IS NULL)                         AS n_missing_p,
           count(*) FILTER (WHERE Q IS NULL)                         AS n_missing_q,
           count(*) FILTER (WHERE S IS NULL OR S <= 0)               AS n_missing_rating,
           count(DISTINCT day)                                       AS n_days_reported
    FROM b
    GROUP BY site_alias, month
    """
    out = con.execute(sql).df()
    days = pd.to_datetime(out["month"] + "-01").dt.days_in_month
    out["n_expected"] = days * 24 * 60 // CONFORMANCE["INTERVAL_MINUTES"]
    out["tol"] = tol
    out["p_tol_vvar"] = p_tol_vvar
    out["v_tol"] = v_tol
    out["zone_rule"] = CONFORMANCE["ZONE_RULE"]
    out["rating_basis"] = config.rating_basis
    out["voltage_aggregation"] = config.voltage_aggregation
    out["reactive_orientation"] = config.reactive_orientation
    return out


def voltvar_metrics(
    con: duckdb.DuckDBPyConnection,
    config=None,
    tol: float | None = None,
    by: str = "site",
    failure_definition: str | None = None,
    counts: pd.DataFrame | None = None,
    **metric_options,
) -> pd.DataFrame:
    """
    The three Volt-VAr metrics and site tags (non-conformance frequency with
    voltage exposure, required response rate, legacy conformance rate), from
    voltvar_zone_counts via bms_sa_review.shared.vvar_metrics.

    by: 'site' (whole study period per site) or 'site_month'.
    metric_options go to conformance_metrics (thresholds, minimums).
    Pass `counts` to reuse a voltvar_zone_counts result.
    """
    from bms_sa_review.shared.vvar_metrics import conformance_metrics, sum_counts

    if counts is None:
        counts = voltvar_zone_counts(con, config, tol)
    if by == "site":
        meta = counts.groupby("site_alias", as_index=False)[
            ["state", "is_three_phase"]
        ].first()
        counts = sum_counts(counts, by=["site_alias"]).merge(meta, on="site_alias")
    elif by != "site_month":
        raise ValueError("by must be 'site' or 'site_month'")
    kw = {"failure_definition": failure_definition} if failure_definition else {}
    return conformance_metrics(counts, **kw, **metric_options)


# Capacity bands used for every "by system size" breakdown, so the bins cannot drift between tables.
CAPACITY_BANDS = [0, 3, 4, 5, 6, 8, 10, 1000]
CAPACITY_LABELS = ["<3", "3-4", "4-5", "5-6", "6-8", "8-10", ">10"]


def _pct(numerator, denominator, decimals: int = 3):
    """
    Percentage with NaN where the denominator is zero.
    """
    import numpy as np

    num = np.asarray(numerator, dtype="float64")
    den = np.asarray(denominator, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(den > 0, 100.0 * num / den, np.nan)
    return np.round(out, decimals)


def enrich_site_day(
    con: duckdb.DuckDBPyConnection, site_day: pd.DataFrame
) -> pd.DataFrame:
    """
    Attach site dimension and capacity to a scored site-day frame.
    """
    meta = con.execute(
        """
        SELECT s.site_alias, s.postcode, s.state AS site_state,
               s.is_three_phase AS site_three_phase, c.s_99
        FROM se_site s LEFT JOIN se_site_capacity c USING (site_alias)
        """
    ).df()
    out = site_day.merge(meta, on="site_alias", how="left")
    # Ordered categorical, NOT object: keeps <3 .. >10 in size order when grouped
    # or sorted, instead of falling back to alphabetical ("<3" after ">10").
    out["capacity_band"] = pd.Categorical(
        pd.cut(out.s_99, bins=CAPACITY_BANDS, labels=CAPACITY_LABELS, right=False),
        categories=CAPACITY_LABELS,
        ordered=True,
    )
    return out


def _site_share(verdicts: pd.DataFrame, by: str) -> pd.DataFrame:
    """Percentage of SITES in each verdict, per group. Uses the 10% site rule."""
    counts = (
        verdicts.groupby([by, "verdict"], observed=True).size().unstack(fill_value=0)
    )
    pct = (100 * counts.div(counts.sum(axis=1), axis=0)).round(2)
    pct.columns = [
        f"pct_sites_{c.replace(' ', '_').replace('-', '_')}" for c in pct.columns
    ]
    out = pct.reset_index()
    out.insert(1, "n_sites", counts.sum(axis=1).values)
    return out


def voltvar_site_table(
    con: duckdb.DuckDBPyConnection,
    site_day: pd.DataFrame,
    config=None,
    adverse: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    One row per site: category percentages, verdict, and everything needed to pick sites to inspect in ``05_site_explorer.ipynb``.
    """
    config = (config or se_params.CONFIG).validate()
    enriched = enrich_site_day(con, site_day)

    cat_cols = [f"{c}_count" for c in Q_CATEGORIES]
    per_site = enriched.groupby("site_alias", as_index=False).agg(
        state=("site_state", "first"),
        postcode=("postcode", "first"),
        is_three_phase=("site_three_phase", "first"),
        s_99=("s_99", "first"),
        capacity_band=("capacity_band", "first"),
        n_days=("day_aest", "nunique"),
        all_intervals=("all_intervals_count", "sum"),
        exposed_intervals=("exposed_count", "sum"),
        assessable_intervals=("total_count", "sum"),
        zone_a_intervals=("zone_a_count", "sum"),
        freq_fail_intervals=("freq_fail_count", "sum"),
        curtailment_eligible=("curtailment_eligible_count", "sum"),
        derating_intervals=("derating_count", "sum"),
        **{c: (c, "sum") for c in cat_cols},
    )

    for cat in Q_CATEGORIES:
        per_site[f"pct_{cat}"] = _pct(
            per_site[f"{cat}_count"], per_site.assessable_intervals
        )
    per_site["reduced_nonconf_count"] = per_site[
        [f"{c}_count" for c in REDUCED_NONCONF]
    ].sum(axis=1)
    per_site["pct_reduced_nonconf"] = _pct(
        per_site.reduced_nonconf_count, per_site.assessable_intervals
    )

    from bms_sa_review.shared.ciccada_config import CONFORMANCE

    # required response rate (headline 1)
    per_site["verdict"] = _verdict(
        per_site.pct_reduced_nonconf / 100.0,
        per_site.zone_a_intervals.where(
            per_site.zone_a_intervals >= CONFORMANCE["MIN_ZONE_A_INTERVALS"], 0
        ),
        config.site_nonconf_threshold,
        empty_label="not assessable",
    )
    # non-conformance frequency (headline 2)
    per_site["pct_frequency_fail"] = _pct(
        per_site.freq_fail_intervals, per_site.all_intervals
    )
    per_site["frequency_verdict"] = _verdict(
        per_site.pct_frequency_fail / 100.0,
        per_site.all_intervals.where(
            per_site.all_intervals >= CONFORMANCE["FREQUENCY_MIN_VALID_INTERVALS"], 0
        ),
        config.site_nonconf_threshold,
        empty_label="not assessable",
    )
    per_site["cohort"] = per_site.is_three_phase.map(
        {True: "three-phase", False: "single-phase"}
    )

    if adverse is not None:
        per_site = per_site.merge(
            adverse[["site_alias", "adverse_class", "ratio_to_required"]],
            on="site_alias",
            how="left",
        )

    cols = (
        [
            "site_alias",
            "cohort",
            "state",
            "postcode",
            "s_99",
            "capacity_band",
            "n_days",
            "all_intervals",
            "exposed_intervals",
            "assessable_intervals",
            "zone_a_intervals",
            "verdict",
            "pct_reduced_nonconf",
            "frequency_verdict",
            "pct_frequency_fail",
        ]
        + [f"pct_{c}" for c in Q_CATEGORIES]
        + ["curtailment_eligible", "derating_intervals"]
    )
    if adverse is not None:
        cols += ["adverse_class", "ratio_to_required"]

    return per_site[cols].sort_values("pct_reduced_nonconf", ascending=False)


def voltwatt_site_table(
    con: duckdb.DuckDBPyConnection, site_day: pd.DataFrame, config=None
) -> pd.DataFrame:
    """One row per site for Volt-Watt: exposure, non-conformance rate and severity."""
    config = (config or se_params.CONFIG).validate()
    enriched = enrich_site_day(con, site_day)

    per_site = enriched.groupby("site_alias", as_index=False).agg(
        state=("site_state", "first"),
        postcode=("postcode", "first"),
        is_three_phase=("site_three_phase", "first"),
        s_99=("s_99", "first"),
        capacity_band=("capacity_band", "first"),
        all_intervals=("all_intervals_count", "sum"),
        exposed_intervals=("total_count", "sum"),
        nonconformant_intervals=("nonconformance_count", "sum"),
        excess_kW_sum=("nonconformance_sum", "sum"),
        exposed_with_derating=("exposed_derating_count", "sum"),
    )
    per_site["pct_nonconformant_of_exposed"] = _pct(
        per_site.nonconformant_intervals, per_site.exposed_intervals
    )
    per_site["excess_Wh"] = per_site.excess_kW_sum * C.INTERVAL_H * 1000.0
    per_site["severity_Wh_per_kVA_per_exposed"] = (
        _pct(per_site.excess_Wh, per_site.s_99 * per_site.exposed_intervals, decimals=6)
        / 100.0
    )
    per_site["verdict"] = _verdict(
        per_site.pct_nonconformant_of_exposed / 100.0,
        per_site.exposed_intervals,
        config.site_nonconf_threshold,
        empty_label="not exposed",
    )
    per_site["cohort"] = per_site.is_three_phase.map(
        {True: "three-phase", False: "single-phase"}
    )
    return per_site.sort_values("pct_nonconformant_of_exposed", ascending=False)


def voltvar_breakdown(
    con: duckdb.DuckDBPyConnection,
    site_day: pd.DataFrame,
    by: str = "site_state",
    config=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Volt-VAr results split by a fleet dimension.
    """
    config = (config or se_params.CONFIG).validate()
    enriched = enrich_site_day(con, site_day)
    if by == "cohort":
        enriched["cohort"] = enriched.is_three_phase.map(
            {True: "three-phase", False: "single-phase"}
        )

    verdicts = voltvar_site_verdicts(site_day, config).merge(
        enriched[["site_alias", by]].drop_duplicates("site_alias"),
        on="site_alias",
        how="left",
    )
    site_pct = _site_share(verdicts, by)
    # second headline: non-conformance frequency verdicts, same layout
    freq_pct = _site_share(
        verdicts.drop(columns="verdict").rename(
            columns={"frequency_verdict": "verdict"}
        ),
        by,
    ).drop(columns="n_sites")
    freq_pct.columns = [by] + [
        c.replace("pct_sites_", "pct_sites_freq_") for c in freq_pct.columns[1:]
    ]
    site_pct = site_pct.merge(freq_pct, on=by, how="left")

    cat_cols = [f"{c}_count" for c in Q_CATEGORIES]
    grouped = (
        enriched.groupby(by, observed=True)
        .agg(
            n_sites=("site_alias", "nunique"),
            assessable_intervals=("total_count", "sum"),
            valid_intervals=("all_intervals_count", "sum"),
            freq_fail_intervals=("freq_fail_count", "sum"),
            **{c: (c, "sum") for c in cat_cols},
        )
        .reset_index()
    )
    grouped["pct_frequency_fail"] = _pct(
        grouped.freq_fail_intervals, grouped.valid_intervals
    )

    for cat in Q_CATEGORIES:
        grouped[f"pct_{cat}"] = _pct(
            grouped[f"{cat}_count"], grouped.assessable_intervals
        )
    grouped["pct_reduced_nonconf"] = _pct(
        grouped[[f"{c}_count" for c in REDUCED_NONCONF]].sum(axis=1),
        grouped.assessable_intervals,
    )

    keep = (
        [by, "n_sites", "assessable_intervals"]
        + [f"pct_{c}" for c in Q_CATEGORIES]
        + ["pct_reduced_nonconf", "valid_intervals", "pct_frequency_fail"]
    )
    out = grouped[keep]
    # Ordered dimensions (capacity_band) sort by the dimension itself; unordered
    # ones by exposure, so the biggest populations lead.
    sort_key = (
        by if isinstance(out[by].dtype, pd.CategoricalDtype) else "assessable_intervals"
    )
    return (
        site_pct.sort_values(by) if sort_key == by else site_pct,
        out.sort_values(sort_key, ascending=(sort_key == by)),
    )


def voltwatt_breakdown(
    con: duckdb.DuckDBPyConnection,
    site_day: pd.DataFrame,
    by: str = "site_state",
    config=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Volt-Watt results split by a fleet dimension.
    """
    config = (config or se_params.CONFIG).validate()
    enriched = enrich_site_day(con, site_day)
    if by == "cohort":
        enriched["cohort"] = enriched.is_three_phase.map(
            {True: "three-phase", False: "single-phase"}
        )

    verdicts = voltwatt_site_verdicts(site_day, config).merge(
        enriched[["site_alias", by]].drop_duplicates("site_alias"),
        on="site_alias",
        how="left",
    )
    site_pct = _site_share(verdicts, by)

    per_site = enriched.groupby(["site_alias", by], observed=True, as_index=False).agg(
        exposed=("total_count", "sum"),
        nonconf=("nonconformance_count", "sum"),
        excess_kW=("nonconformance_sum", "sum"),
        s_99=("s_99", "first"),
    )
    per_site["excess_Wh"] = per_site.excess_kW * C.INTERVAL_H * 1000.0
    per_site["capacity_exposure"] = per_site.s_99 * per_site.exposed

    grouped = (
        per_site.groupby(by, observed=True)
        .agg(
            n_sites=("site_alias", "nunique"),
            sites_exposed=("exposed", lambda x: int((x > 0).sum())),
            exposed_intervals=("exposed", "sum"),
            nonconformant_intervals=("nonconf", "sum"),
            excess_Wh=("excess_Wh", "sum"),
            capacity_exposure=("capacity_exposure", "sum"),
        )
        .reset_index()
    )

    grouped["pct_intervals_nonconformant"] = _pct(
        grouped.nonconformant_intervals, grouped.exposed_intervals
    )
    grouped["severity_Wh_per_kVA_per_exposed"] = (
        _pct(grouped.excess_Wh, grouped.capacity_exposure, decimals=6) / 100.0
    )

    sort_key = (
        by
        if isinstance(grouped[by].dtype, pd.CategoricalDtype)
        else "exposed_intervals"
    )
    return (
        site_pct.sort_values(by) if sort_key == by else site_pct,
        grouped.sort_values(sort_key, ascending=(sort_key == by)),
    )


def voltvar_summary(site_day: pd.DataFrame, by_cohort: bool = True) -> pd.DataFrame:
    """
    Fleet Volt-VAr conformance rates.
    """
    frame = site_day.copy()
    keys = ["is_three_phase"] if by_cohort else []

    reduced_cols = [f"{c}_count" for c in REDUCED_NONCONF]
    frame["reduced_nonconf_count"] = frame[reduced_cols].sum(axis=1)
    # Q-bucket percentages below use the REQUIRED RESPONSE RATE population
    # (zone A + failing zone C); reduced_nonconf_pct is the fleet-level
    # required response failure share. frequency_fail_pct_of_valid is the
    # second headline (strict failures / every valid interval).

    rows = []
    for key, group in frame.groupby(keys) if keys else [((), frame)]:
        assessable = int(group.total_count.sum())
        all_int = int(group.all_intervals_count.sum())
        exposed = int(group.exposed_count.sum())
        # capability_assessable is scored over the whole cohort, not just the
        # exposed (V > 240) population -- exposed and assessable are independent
        # filters, not nested. "of exposed" needs the AND of the two, never
        # `assessable` (all-cohort) divided by `exposed`, which is not a valid
        # fraction (was observed to exceed 100%).
        assessable_exposed = int(group.assessable_exposed_count.sum())

        def pct(n, denom):
            return round(100 * n / denom, 3) if denom else float("nan")

        row = {
            "cohort": ("three-phase" if key[0] else "single-phase")
            if keys
            else "all sites",
            "n_sites": group.site_alias.nunique(),
            "all_intervals": all_int,
            "exposed_intervals": exposed,
            "pct_exposed_of_all": pct(exposed, all_int),
            "capability_assessable_intervals": assessable,
            "assessable_and_exposed_intervals": assessable_exposed,
            "pct_assessable_of_exposed": pct(assessable_exposed, exposed),
        }
        # Counts AND percentages side by side. The percentage denominator is the
        # required-response population (zone A + failing zone C);
        # frequency_fail_pct_of_valid (below) is the one that uses all intervals.
        for c in Q_CATEGORIES:
            n = int(group[f"{c}_count"].sum())
            row[f"{c}_intervals"] = n
            row[f"{c}_pct"] = pct(n, assessable)
        reduced = int(group.reduced_nonconf_count.sum())
        row["reduced_nonconf_intervals"] = reduced
        row["reduced_nonconf_pct"] = pct(reduced, assessable)
        freq = int(group.freq_fail_count.sum())
        row["frequency_fail_intervals"] = freq
        row["frequency_fail_pct_of_valid"] = pct(freq, all_int)
        row["curtailment_eligible_intervals"] = int(
            group.curtailment_eligible_count.sum()
        )
        rows.append(row)
    return pd.DataFrame(rows)


# The two site-denominator conventions
#: ``assessed``  matches original and ``bms_sa_review``.
#  In``Volt-Watt-Trino.ipynb`` the build carries ``HAVING avg(voltage) > 253``, so
#:   a site that never saw high voltage produces no rows at all and cannot reach
#:   any downstream rate. ``conformance_metrics.aggregate_sites`` does the same
#:   thing explicitly with ``d[d[denominator] >= min_intervals]``.
#:   Question answered: *of the inverters actually tested, how many passed?*
#:
#: ``all``  keeps never-tested sites as their own category. Question answered:
#:   *what share of the fleet has demonstrated conformance?* On this fleet ~71% of
#:   sites never reach 253 V, so the distinction moves the Volt-Watt headline from
#:   80% to 23%.
#
#: Neither convention counts a never-tested site as CONFORMANT.
DENOMINATOR_CONVENTIONS = {
    "assessed": "sites with >= min_intervals in the denominator "
    "(original / bms_sa_review)",
    "all": "every site in the cohort, never-tested ones as their own category",
}


def _apply_denominator(frame, denominator, count_col, min_intervals):
    """Filter a per-site frame to the chosen convention. Shared by both modes."""
    if denominator not in DENOMINATOR_CONVENTIONS:
        raise ValueError(
            f"denominator must be one of {sorted(DENOMINATOR_CONVENTIONS)}, "
            f"got {denominator!r}"
        )
    if denominator == "assessed":
        return frame[frame[count_col].fillna(0) >= min_intervals].copy()
    return frame


#: The two headline metrics (agreed 5 Dec 2026), same as Solar Analytics.
HEADLINE_METRICS = ("required_response_rate", "nonconformance_frequency")


def is_voltwatt_ghi_frame(site_day: pd.DataFrame) -> bool:
    """True for a ``voltwatt_ghi_site_day`` frame (the Volt-Watt headline)."""
    return "response_required_count" in site_day.columns


def headline_verdicts(
    site_day: pd.DataFrame,
    mode: str = "voltvar",
    metric: str = "required_response_rate",
    config=None,
) -> pd.DataFrame:
    """
    One row per site, one metric, in a common layout, for every SolarEdge
    table, figure, sweep and joint view:

        site_alias, is_three_phase, state, verdict, fraction,
        numerator, denominator  (the counts the fraction is taken over),
        min_count               (the count the not-assessable minimum is on),
        mode, metric, denominator_label

    mode:
      * ``"voltvar"``  -- ``voltvar_site_day`` frame
      * ``"voltwatt"`` -- ``voltwatt_ghi_site_day`` frame (headline)
      * ``"voltwatt_max_output"`` -- ``voltwatt_site_day`` frame, COMPARISON
        only (P above the ceiling / exposed intervals, no sun test; metric is
        ignored).
    metric: ``"required_response_rate"`` or ``"nonconformance_frequency"``.
    """
    from bms_sa_review.shared.ciccada_config import CONFORMANCE

    config = (config or se_params.CONFIG).validate()
    if mode == "voltwatt_max_output":
        v = voltwatt_site_verdicts(site_day, config)
        out = v.assign(
            fraction=v.nonconf_fraction,
            numerator=v.nonconf,
            denominator=v.exposed,
            min_count=v.exposed,
        )
        out["metric"] = "maximum_output_rate"
        out["denominator_label"] = "exposed intervals (ceiling below 100%), no sun test"
    else:
        if metric not in HEADLINE_METRICS:
            raise ValueError(
                f"metric must be one of {HEADLINE_METRICS}, got {metric!r}"
            )
        if mode == "voltvar":
            v = voltvar_site_verdicts(site_day, config)
            rr = dict(
                numerator=v.reduced_nonconf,
                denominator=v.assessable,
                min_count=v.zone_a,
                label="zone A + failing zone C (min 10 zone A)",
            )
        elif mode == "voltwatt":
            if not is_voltwatt_ghi_frame(site_day):
                raise ValueError(
                    "mode='voltwatt' needs the voltwatt_ghi_site_day frame (the "
                    "headline); use mode='voltwatt_max_output' for voltwatt_site_day"
                )
            v = voltwatt_ghi_site_verdicts(site_day, config)
            rr = dict(
                numerator=v.nonconf,
                denominator=v.exposed,
                min_count=v.response_required,
                label="estimate above the ceiling + failures (min 10 response-required)",
            )
        else:
            raise ValueError(f"unknown mode {mode!r}")
        if metric == "required_response_rate":
            out = v.assign(
                fraction=v.nonconf_fraction,
                numerator=rr["numerator"],
                denominator=rr["denominator"],
                min_count=rr["min_count"],
            )
            out["denominator_label"] = rr["label"]
        else:
            numer = v.freq_fail if mode == "voltvar" else v.nonconf
            out = v.assign(
                verdict=v.frequency_verdict,
                fraction=v.frequency_fraction,
                numerator=numer,
                denominator=v.valid,
                min_count=v.valid,
            )
            out["denominator_label"] = (
                f"every valid interval (min {CONFORMANCE['FREQUENCY_MIN_VALID_INTERVALS']})"
            )
        out["metric"] = metric
    out["mode"] = mode
    keep = [
        "site_alias",
        "is_three_phase",
        "state",
        "verdict",
        "fraction",
        "numerator",
        "denominator",
        "min_count",
        "mode",
        "metric",
        "denominator_label",
    ]
    return out[keep].copy()


def headline_crosstab(
    site_day: pd.DataFrame, mode: str = "voltvar", config=None
) -> pd.DataFrame:
    """Sites by verdict and cohort for BOTH headline metrics, side by side."""
    frames = []
    for m in HEADLINE_METRICS:
        h = headline_verdicts(site_day, mode, m, config)
        h["cohort"] = h.is_three_phase.map({False: "single-phase", True: "three-phase"})
        t = pd.crosstab(h.cohort, h.verdict, margins=True, margins_name="all sites")
        conf = t["conformant"] if "conformant" in t else 0
        nonc = t["non-conformant"] if "non-conformant" in t else 0
        assessed = (conf + nonc).replace(0, np.nan)
        t["pct_conformant_of_assessable"] = (100 * conf / assessed).round(1)
        t.columns = pd.MultiIndex.from_product([[m], t.columns])
        frames.append(t)
    return pd.concat(frames, axis=1)


def headline_breakdown(
    con,
    site_day: pd.DataFrame,
    mode: str = "voltvar",
    by: str = "site_state",
    config=None,
) -> pd.DataFrame:
    """
    Both headline metrics by a fleet dimension (``site_state``,
    ``capacity_band``, ``postcode`` or ``cohort``): sites, assessable sites
    and % of assessable sites conformant, for the required response rate and
    the frequency, plus the pooled interval failure share of each.
    mode as in ``headline_verdicts`` ("voltvar", "voltwatt" with the GHI frame).
    """
    enriched = enrich_site_day(con, site_day)
    if by == "cohort":
        enriched["cohort"] = enriched.is_three_phase.map(
            {True: "three-phase", False: "single-phase"}
        )
    dims = enriched[["site_alias", by]].drop_duplicates("site_alias")
    out = None
    for m in HEADLINE_METRICS:
        h = headline_verdicts(site_day, mode, m, config).merge(
            dims, on="site_alias", how="left"
        )
        h["ok"] = h.verdict.isin(["conformant", "non-conformant"])
        h["conf"] = h.verdict == "conformant"
        g = (
            h.groupby(by, observed=True)
            .agg(
                n_sites=("site_alias", "nunique"),
                assessable=("ok", "sum"),
                conformant=("conf", "sum"),
                numerator=("numerator", "sum"),
                denominator=("denominator", "sum"),
            )
            .reset_index()
        )
        short = "rr" if m == "required_response_rate" else "freq"
        g[f"{short}_assessable_sites"] = g.assessable
        g[f"{short}_pct_conformant"] = _pct(g.conformant, g.assessable)
        g[f"{short}_pct_intervals_fail"] = _pct(g.numerator, g.denominator)
        keep = [
            by,
            f"{short}_assessable_sites",
            f"{short}_pct_conformant",
            f"{short}_pct_intervals_fail",
        ]
        out = (
            g[[by, "n_sites"] + keep[1:]] if out is None else out.merge(g[keep], on=by)
        )
    return out.sort_values(
        by if isinstance(out[by].dtype, pd.CategoricalDtype) else "n_sites",
        ascending=isinstance(out[by].dtype, pd.CategoricalDtype),
    )


VERDICT_MEASURES = {
    "pct_sites": ("% of sites", "one vote each"),
    "pct_intervals": ("% of intervals", "volume-weighted"),
    "kvarh": ("kVArh shortfall", "absolute"),
    "kvarh_per_kw_per_h": ("kVArh / kW / h", "normalised"),
}


def site_verdict_measures(
    site_day: pd.DataFrame,
    config=None,
    by_cohort: bool = True,
    denominator: str = "all",
    min_intervals: int = 1,
    metric: str = "required_response_rate",
) -> pd.DataFrame:
    """
    The 10% site verdict expressed in the same four currencies as
    ``voltvar_measures``, so the two figures can be read against each other.

    Every site gets one verdict; this then asks, for each verdict, what share of
    SITES, of assessable INTERVALS, of shortfall kVArh, and what normalised rate
    it accounts for. Reported per cohort by default, for the D6 reason.

    Only reduced non-conformance (adverse + inactive + significant shortfall)
    counts toward the kVArh attributed to a verdict -- the same three categories
    the verdict itself is computed from, so the energy column and the pass/fail
    decision cannot disagree about what "non-conformance" means.

    ``denominator`` selects which sites are counted; see
    ``DENOMINATOR_CONVENTIONS``. ``"all"`` (default here) keeps
    ``not assessable`` sites visible as their own category; ``"assessed"``
    reproduces the original study's population.
    """
    import numpy as np

    config = (config or se_params.CONFIG).validate()
    # metric: "required_response_rate" (default) or "nonconformance_frequency";
    # pct_intervals is then over that metric's denominator. "assessed" drops
    # the metric's not-assessable sites.
    h = headline_verdicts(site_day, "voltvar", metric, config)
    verdicts = h[["site_alias", "verdict", "is_three_phase"]].assign(
        assessable=h.denominator,
        _ok=h.verdict.isin(["conformant", "non-conformant"]).astype(int),
    )

    energy_cols = [f"{c}_sum" for c in REDUCED_NONCONF]
    pu_cols = [f"{c}_pu_sum" for c in REDUCED_NONCONF]
    per_site = site_day.groupby("site_alias", as_index=False).agg(
        **{c: (c, "sum") for c in energy_cols + pu_cols},
    )
    per_site["kvar_sum"] = per_site[energy_cols].sum(axis=1)
    per_site["pu_sum"] = per_site[pu_cols].sum(axis=1)
    frame = verdicts.merge(per_site, on="site_alias", how="left")
    frame["cohort"] = frame.is_three_phase.map(
        {True: "three-phase", False: "single-phase"}
    )
    frame = _apply_denominator(frame, denominator, "_ok", 1)

    keys = ["cohort"] if by_cohort else []
    rows = []
    for key, group in frame.groupby(keys) if keys else [((), frame)]:
        cohort = key[0] if keys else "all sites"
        n_sites = len(group)
        assessable = float(group.assessable.sum())
        for verdict, sub in group.groupby("verdict"):
            sub_assessable = float(sub.assessable.sum())
            rows.append(
                {
                    "cohort": cohort,
                    "metric": metric,
                    "denominator": denominator,
                    "verdict": verdict,
                    "n_sites": len(sub),
                    "pct_sites": _pct(len(sub), n_sites),
                    "pct_intervals": _pct(sub_assessable, assessable),
                    "kvarh": round(float(sub.kvar_sum.sum()) * C.INTERVAL_H, 2),
                    # Normalised by THIS verdict's own assessable time, so it reads
                    # as "how badly did these sites behave while we watched them",
                    # not "how much of the fleet's shortfall did they cause".
                    "kvarh_per_kw_per_h": round(
                        float(sub.pu_sum.sum()) / sub_assessable, 5
                    )
                    if sub_assessable > 0
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def voltvar_measures(
    site_day: pd.DataFrame, config=None, by_cohort: bool = True
) -> pd.DataFrame:
    """
    The same Volt-VAr result expressed four ways, as one tidy frame.

    Milestone 3 reported Volt-VAr four times over because no single denominator
    answers every question, and the four disagree in informative ways. Returned
    long, one row per (cohort, category, measure):

    ``pct_intervals``
        Share of required-response intervals in each category. Counts every
        interval equally, so a site reporting all year outweighs one reporting a
        week. Answers "how often does this happen".

    ``pct_sites``
        Share of sites for which that category alone exceeds
        ``config.site_nonconf_threshold`` (10%) of their assessable intervals --
        the same rule the site verdict uses, applied per category. One vote per
        site regardless of data volume. Answers "how many inverters".

    ``kvarh``
        Total reactive-energy shortfall, sum over intervals of
        ``least(|Q - Q_min|, |Q - Q_max|)`` x ``INTERVAL_H``. This is the Milestone #3
        ``sum(Q_adverse)`` etc. converted from kvar-intervals into kVArh. It is
        size- and volume-weighted: big sites and long records dominate. Answers
        "how much reactive support was actually missing".

    ``kvarh_per_kw_per_h``
        The same energy normalised by site rating and by assessable time. Because
        both the numerator and the denominator carry ``INTERVAL_H``, it reduces to
        the MEAN PER-UNIT SHORTFALL over assessable intervals -- dimensionless,
        comparable across fleet sizes and reporting periods. 0.10 means the fleet
        sat, on average, a tenth of a per-unit kvar outside its allowed band.
        Answers "how badly, per inverter, per hour".

    Read them together. A category that is large in ``pct_intervals`` but small in
    ``kvarh`` is a frequent near-miss; large in ``kvarh`` but small in
    ``pct_intervals`` is a rare, severe failure concentrated in big systems.
    """
    import numpy as np

    config = (config or se_params.CONFIG).validate()
    frame = site_day.copy()
    keys = ["is_three_phase"] if by_cohort else []

    per_site = frame.groupby(
        (["is_three_phase"] if by_cohort else []) + ["site_alias"], as_index=False
    ).agg(
        {
            "total_count": "sum",
            **{f"{c}_count": "sum" for c in Q_CATEGORIES},
            **{f"{c}_sum": "sum" for c in Q_CATEGORIES},
            **{f"{c}_pu_sum": "sum" for c in Q_CATEGORIES},
        }
    )

    rows = []
    groups = per_site.groupby(keys) if keys else [((), per_site)]
    for key, g in groups:
        cohort = ("three-phase" if key[0] else "single-phase") if keys else "all sites"
        assessable = float(g.total_count.sum())
        # Only sites with something to assess get a vote; a site with no
        # assessable intervals is absent, not conformant.
        votes = g[g.total_count > 0]
        n_votes = len(votes)

        for cat in Q_CATEGORIES:
            site_frac = votes[f"{cat}_count"] / votes.total_count
            rows.append(
                {
                    "cohort": cohort,
                    "category": cat,
                    "n_sites": n_votes,
                    "assessable_intervals": int(assessable),
                    "pct_intervals": _pct(g[f"{cat}_count"].sum(), assessable),
                    "pct_sites": _pct(
                        (site_frac > config.site_nonconf_threshold).sum(), n_votes
                    ),
                    "kvarh": round(float(g[f"{cat}_sum"].sum()) * C.INTERVAL_H, 2),
                    "kvarh_per_kw_per_h": round(
                        float(g[f"{cat}_pu_sum"].sum()) / assessable, 5
                    )
                    if assessable > 0
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


MEASURES = {
    "pct_intervals": ("% of assessable intervals", ""),
    "pct_sites": ("% of sites over the 10% rule", ""),
    "kvarh": ("Reactive energy shortfall (kVArh)", "size- and volume-weighted total"),
    "kvarh_per_kw_per_h": (
        "kVArh / kW / h",
        "mean per-unit shortfall, size-normalised",
    ),
}


def _safe_fraction(numerator, denominator):
    """Elementwise ratio with a float NaN (not pd.NA) where the denominator is zero."""
    import numpy as np

    return np.where(
        denominator.to_numpy() > 0,
        numerator.to_numpy() / np.maximum(denominator.to_numpy(), 1),
        np.nan,
    )


def _verdict(fraction, denominator, threshold: float, empty_label: str):
    """
    Site verdict from a non-conformance fraction.

    Written as explicit boolean logic rather than ``pd.cut``, which silently
    produces a nullable Categorical and then raises "boolean value of NA is
    ambiguous" the moment a site has an empty denominator.

    A site with no assessable or exposed intervals gets ``empty_label``, NOT
    "conformant". Scoring an unobserved site as passing is how a conformance rate
    quietly becomes a measure of coverage instead.
    """
    import numpy as np

    # <= threshold, matching the ORIGINAL SolA2024 analysis
    # (OEM_installDate_confrate.ipynb):
    #     conf_data    = ... where nonconf_ratio <= .1
    #     nonconf_data = ... where nonconf_ratio >  .1
    # A site sitting exactly on 0.10 is CONFORMANT.
    #
    # Note bms_sa_review.conformance_metrics.aggregate_sites uses strict `<`
    # instead. The two differ only for a ratio of exactly 0.10, which no site in
    # this fleet hits, but the original is followed here for comparability.
    verdict = np.where(fraction <= threshold, "conformant", "non-conformant")
    return np.where(denominator.to_numpy() > 0, verdict, empty_label)


def voltvar_site_verdicts(site_day: pd.DataFrame, config=None) -> pd.DataFrame:
    """
    One row per site with the TWO headline metrics (same as Solar Analytics):

    * required response rate -> ``verdict`` / ``nonconf_fraction``:
      (zone A + zone C failures) / (zone A + zone C failures), failures =
      adverse + inactive + significant shortfall; "not assessable" below
      MIN_ZONE_A_INTERVALS zone A timestamps.
    * non-conformance frequency -> ``frequency_verdict`` / ``frequency_fraction``:
      strict failures (+ deadband violation and over-response) / every valid
      timestamp; "not assessable" below FREQUENCY_MIN_VALID_INTERVALS.
      OEM data mostly lack nights, so this reads higher than Solar Analytics.
    Conformant if the share is <= site_nonconf_threshold (10%).
    """
    from bms_sa_review.shared.ciccada_config import CONFORMANCE

    config = (config or se_params.CONFIG).validate()
    reduced_cols = [f"{c}_count" for c in REDUCED_NONCONF]
    site = site_day.groupby("site_alias", as_index=False).agg(
        is_three_phase=("is_three_phase", "first"),
        state=("state", "first"),
        assessable=("total_count", "sum"),
        zone_a=("zone_a_count", "sum"),
        exposed=("exposed_count", "sum"),
        valid=("all_intervals_count", "sum"),
        freq_fail=("freq_fail_count", "sum"),
        **{c: (c, "sum") for c in reduced_cols},
    )
    site["reduced_nonconf"] = site[reduced_cols].sum(axis=1)
    site["nonconf_fraction"] = _safe_fraction(site.reduced_nonconf, site.assessable)
    ok = site.zone_a.where(site.zone_a >= CONFORMANCE["MIN_ZONE_A_INTERVALS"], 0)
    site["verdict"] = _verdict(
        site.nonconf_fraction,
        ok,
        config.site_nonconf_threshold,
        empty_label="not assessable",
    )
    site["frequency_fraction"] = _safe_fraction(site.freq_fail, site.valid)
    okf = site.valid.where(
        site.valid >= CONFORMANCE["FREQUENCY_MIN_VALID_INTERVALS"], 0
    )
    site["frequency_verdict"] = _verdict(
        site.frequency_fraction,
        okf,
        config.site_nonconf_threshold,
        empty_label="not assessable",
    )
    return site


def voltvar_impact_distribution(
    con: duckdb.DuckDBPyConnection, config=None, params=None, bins: int = 40
) -> pd.DataFrame:
    """Histogram of the signed Q_impact ratio, by cohort. 1.0 = at the required edge."""
    config = (config or se_params.CONFIG).validate()
    params = (params or se_params.PARAMS).validate()
    return con.execute(
        f"""
        WITH scored AS ({voltvar_interval_sql(config, params)})
        SELECT CASE WHEN is_three_phase THEN 'three-phase' ELSE 'single-phase' END AS cohort,
               round(least(greatest(Q_impact, -2.0), 3.0) * {bins} / 5.0) * 5.0 / {bins}
                                                            AS q_impact_bin,
               count(*)                                     AS n_intervals
        FROM scored
        WHERE capability_assessable = 1 AND Q_impact IS NOT NULL
        GROUP BY 1, 2 ORDER BY 1, 2
        """
    ).df()


# ═══════════════════════════════════════════════════════════════════════════
# D10. VOLT-WATT
# ═══════════════════════════════════════════════════════════════════════════


def voltwatt_site_day(con: duckdb.DuckDBPyConnection, config=None) -> pd.DataFrame:
    """
    Volt-Watt conformance, one row per (site, AEST date).

    An interval is *exposed* when the Volt-Watt ceiling (curve at V - V tol,
    plus P tol) is below 100% (shared zone rule 'band'; 'voltage': above
    253 V), and non-conformant when measured P exceeds that ceiling.

    Without a counterfactual this is the "basic" variant only: it detects
    generating ABOVE the ceiling, but cannot distinguish an inverter that
    correctly curtailed from one that simply had no sun. The GHI variant
    (``conformance_voltwattghi``) needs D12 irradiance and is not runnable yet.

    Note also from D6 that only ~0.96% of intervals exceed 253 V, so the exposed
    population is thin and site-level rates will be noisy. Report counts alongside
    percentages.
    """
    config = (config or se_params.CONFIG).validate()
    rating = contract.capacity_column(config.rating_basis)
    v = contract.voltage_sql(config.voltage_aggregation, "i")

    # Round before the strict boundary test, as the original does, so that
    # floating-point noise cannot flip an interval across 253.0 V.
    v_scored = "round(V, 6)"
    from bms_sa_review.shared.as4777_curves import vw_ceiling_sql, vw_exposed_sql

    # Ceiling = curve at V - V tol, + P tol (config.tolerance_fraction, as before);
    # exposure follows the shared zone rule (ceiling below 100% / V > 253 V).
    exposed = vw_exposed_sql(
        v_scored, "rating_capacity", config.tolerance_fraction, config.v_tol_fraction
    )
    ceiling = vw_ceiling_sql(
        v_scored, "rating_capacity", config.tolerance_fraction, config.v_tol_fraction
    )

    return con.execute(
        f"""
        WITH data AS (
            SELECT i.site_alias, i.ts_aest, i.P_kW, {v} AS V,
                   {rating} AS rating_capacity,
                   i.derating_active, s.is_three_phase, s.state
            FROM se_interval i
            {contract.cohort_join_sql('i')}
            WHERE {contract.cohort_where_sql(config)}
              AND i.P_kW IS NOT NULL AND {v} IS NOT NULL
        ),
        limits AS (
            SELECT *, {ceiling} AS max_P_volt_watt FROM data
        ),
        scored AS (
            SELECT *,
                   CASE WHEN {exposed}
                        THEN greatest(0, P_kW - max_P_volt_watt)
                        ELSE NULL END AS nonconformance_voltwatt
            FROM limits
        )
        SELECT site_alias,
               any_value(is_three_phase)                        AS is_three_phase,
               any_value(state)                                 AS state,
               CAST(ts_aest AS DATE)                            AS day_aest,
               any_value(rating_capacity)                       AS rating_kva,
               sum(P_kW)                                        AS P_kW_sum,
               sum(nonconformance_voltwatt)                     AS nonconformance_sum,
               -- Excess divided by the site's own rating, so a 5 kVA and a 15 kVA
               -- system contribute on the same scale to the normalised metric.
               sum(nonconformance_voltwatt / nullif(rating_capacity, 0))
                                                                AS nonconformance_pu_sum,
               count(*) FILTER (WHERE nonconformance_voltwatt > 0)
                                                                AS nonconformance_count,
               count(*)                                         AS all_intervals_count,
               count(*) FILTER (WHERE {exposed})                AS total_count,
               count(*) FILTER (WHERE {exposed} AND derating_active)
                                                                AS exposed_derating_count,
               '{config.rating_basis}'                          AS rating_basis
        FROM scored
        GROUP BY site_alias, CAST(ts_aest AS DATE)
        """
    ).df()


def voltwatt_summary(site_day: pd.DataFrame, by_cohort: bool = True) -> pd.DataFrame:
    """Fleet Volt-Watt rates. ``exposed`` is the denominator, not all intervals."""
    keys = ["is_three_phase"] if by_cohort else []
    rows = []
    for key, group in site_day.groupby(keys) if keys else [((), site_day)]:
        exposed = group.total_count.sum()
        nonconf = group.nonconformance_count.sum()
        rows.append(
            {
                "cohort": ("three-phase" if key[0] else "single-phase")
                if keys
                else "all sites",
                "n_sites": group.site_alias.nunique(),
                "sites_exposed": group.loc[
                    group.total_count > 0, "site_alias"
                ].nunique(),
                "all_intervals": int(group.all_intervals_count.sum()),
                "exposed_intervals": int(exposed),
                "nonconformant_intervals": int(nonconf),
                "nonconformant_pct_of_exposed": (
                    100 * nonconf / exposed if exposed else float("nan")
                ),
                "excess_kWh": group.nonconformance_sum.sum() * C.INTERVAL_H,
                "exposed_with_derating_flag": int(group.exposed_derating_count.sum()),
            }
        )
    return pd.DataFrame(rows)


def voltwatt_site_verdicts(site_day: pd.DataFrame, config=None) -> pd.DataFrame:
    """COMPARISON ONLY: Volt-Watt maximum-output verdict (P above the ceiling /
    exposed intervals, no sun test). Headlines: voltwatt_ghi_site_verdicts."""
    config = (config or se_params.CONFIG).validate()
    site = site_day.groupby("site_alias", as_index=False).agg(
        is_three_phase=("is_three_phase", "first"),
        state=("state", "first"),
        exposed=("total_count", "sum"),
        nonconf=("nonconformance_count", "sum"),
        excess_kW_sum=("nonconformance_sum", "sum"),
    )
    site["nonconf_fraction"] = _safe_fraction(site.nonconf, site.exposed)
    site["verdict"] = _verdict(
        site.nonconf_fraction,
        site.exposed,
        config.site_nonconf_threshold,
        empty_label="not exposed",
    )
    return site


VW_VERDICT_MEASURES = {
    "pct_sites": ("% of sites", "one vote each"),
    "pct_intervals": ("% of exposed intervals", "volume-weighted"),
    "kwh": ("kWh over the ceiling", "absolute"),
    "kwh_per_kw_per_h": ("kWh / kW / h", "normalised"),
}


def voltwatt_verdict_measures(
    site_day: pd.DataFrame,
    config=None,
    by_cohort: bool = True,
    denominator: str = "all",
    min_intervals: int = 1,
    metric: str = "required_response_rate",
) -> pd.DataFrame:
    """
    The Volt-Watt 10% verdict in the same four currencies as the Volt-VAr one.

    Deliberately parallel to ``site_verdict_measures`` so the two figures can be
    read side by side, with two differences that follow from the standard:

    * the denominator is **exposed** intervals (V > 253 V), not
      capability-assessable ones -- Volt-Watt has no 20%-of-rating floor, but a
      site that never saw high voltage was never tested;
    * the energy is **kWh of active power above the ceiling**, not kVArh of
      missing reactive power. Volt-Watt non-conformance means generating too much,
      so the quantity is real energy that should not have been exported.

    Sites with no exposed intervals carry the verdict ``not exposed``. They are
    not conformant; they were never asked the question.

    ``denominator="assessed"`` drops them entirely, which is what the original
    study did -- ``HAVING avg(voltage) > 253`` in ``Volt-Watt-Trino.ipynb`` means
    a never-exposed site produces no rows to aggregate. See
    ``DENOMINATOR_CONVENTIONS``.
    """
    import numpy as np

    config = (config or se_params.CONFIG).validate()
    # HEADLINE when given the voltwatt_ghi_site_day frame (metric = required
    # response rate or frequency); the basic voltwatt_site_day frame gives the
    # maximum-output COMPARISON (metric ignored).
    mode = "voltwatt" if is_voltwatt_ghi_frame(site_day) else "voltwatt_max_output"
    h = headline_verdicts(site_day, mode, metric, config)
    metric = h.metric.iloc[0] if len(h) else metric
    verdicts = h[["site_alias", "verdict", "is_three_phase"]].assign(
        exposed=h.denominator,
        _ok=h.verdict.isin(["conformant", "non-conformant"]).astype(int),
    )

    per_site = site_day.groupby("site_alias", as_index=False).agg(
        excess_kW_sum=("nonconformance_sum", "sum"),
        excess_pu_sum=("nonconformance_pu_sum", "sum"),
    )
    frame = verdicts.merge(per_site, on="site_alias", how="left")
    frame["cohort"] = frame.is_three_phase.map(
        {True: "three-phase", False: "single-phase"}
    )
    frame = _apply_denominator(frame, denominator, "_ok", 1)

    keys = ["cohort"] if by_cohort else []
    rows = []
    for key, group in frame.groupby(keys) if keys else [((), frame)]:
        cohort = key[0] if keys else "all sites"
        n_sites = len(group)
        exposed_total = float(group.exposed.sum())
        for verdict, sub in group.groupby("verdict"):
            sub_exposed = float(sub.exposed.sum())
            rows.append(
                {
                    "cohort": cohort,
                    "metric": metric,
                    "denominator": denominator,
                    "verdict": verdict,
                    "n_sites": len(sub),
                    "pct_sites": _pct(len(sub), n_sites),
                    "pct_intervals": _pct(sub_exposed, exposed_total),
                    "kwh": round(float(sub.excess_kW_sum.sum()) * C.INTERVAL_H, 2),
                    "kwh_per_kw_per_h": round(
                        float(sub.excess_pu_sum.sum()) / sub_exposed, 5
                    )
                    if sub_exposed > 0
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def voltwatt_ghi_site_day(con: duckdb.DuckDBPyConnection, config=None) -> pd.DataFrame:
    """
    Volt-Watt HEADLINE metrics (agreed 5 Dec 2026), one row per (site, AEST
    date). "Estimate" = the D12 GHI counterfactual (uncurtailed_P).

    REQUIRED RESPONSE RATE:
        failures    = exposed intervals with P above the ceiling
        denominator = ``total_count``: exposed intervals where the estimate is
                      above the ceiling (a response was required:
                      ``response_required_count``) OR P is above the ceiling
                      (a failure whatever the estimate says)
        failure split: ``nonconformance_confirmed_count`` (estimate also above)
                      and measured-only (= nonconformance_count - confirmed)
        Missing estimate + P at or below the ceiling is unknown, not a pass.
        (Milestone #3 counted those intervals as passes and dropped P above the
        ceiling when the estimate was below; both changed.)
    NON-CONFORMANCE FREQUENCY:
        ``nonconformance_count`` / ``valid_count`` (every valid interval that
        day, any voltage). Needs no estimate.

    Curtailment (separate): ``curtailment_*`` = estimate - P where the
    estimate is above the curve at the MEASURED V + P tol and P is below it,
    over every interval above 253 V.

    Requires ``se_uncurtailedpv``. Notebook 04 section 5 builds it; the BOM
    extract alone is not enough.
    """
    config = (config or se_params.CONFIG).validate()
    if not C.store_path("se_uncurtailedpv").exists():
        raise FileNotFoundError(
            "se_uncurtailedpv not found -- the response-supported Volt-Watt test "
            "needs the D12 counterfactual.\n"
            f"  expected: {C.store_path('se_uncurtailedpv')}\n"
            "  Notebook 04 section 5 builds it (build_structured -> fit_ghi_model\n"
            "  -> build_uncurtailedpv). Running the BOM extract alone is not enough:\n"
            "  that lands irradiance, it does not fit the per-site PV model.\n"
            "  Section 5a (voltwatt_site_day) runs without it."
        )

    rating = contract.capacity_column(config.rating_basis)
    v = contract.voltage_sql(config.voltage_aggregation, "i")
    v_scored = "round(V, 6)"
    from bms_sa_review.shared.as4777_curves import vw_ceiling_sql, vw_exposed_sql

    # CONFORMANCE (agreed rules): ceiling = curve at V - V tol, + P tol;
    # exposed when that ceiling is below 100% (shared zone rule).
    exposed = vw_exposed_sql(
        v_scored, "rating_capacity", config.tolerance_fraction, config.v_tol_fraction
    )
    ceiling = vw_ceiling_sql(
        v_scored, "rating_capacity", config.tolerance_fraction, config.v_tol_fraction
    )
    # CURTAILMENT (physical estimate, measured values): every interval above
    # 253 V (the whole 253-260 V ramp), limit = curve at the MEASURED V + P tol.
    curt_exposed = f"({v_scored} > {_A['VW']['V1']})"
    curt_limit = vw_ceiling_sql(
        v_scored, "rating_capacity", config.tolerance_fraction, 0.0
    )

    out = con.execute(
        f"""
        WITH data AS (
            SELECT i.site_alias, i.ts_aest, i.P_kW, {v} AS V,
                   {rating} AS rating_capacity,
                   s.is_three_phase, s.state
            FROM se_interval i
            {contract.cohort_join_sql('i')}
            WHERE {contract.cohort_where_sql(config)}
              AND i.P_kW IS NOT NULL AND {v} IS NOT NULL
        ),
        valid_days AS (
            -- frequency denominator: every valid interval, any voltage
            SELECT site_alias, CAST(ts_aest AS DATE) AS day_aest,
                   any_value(is_three_phase) AS is_three_phase,
                   any_value(state) AS state,
                   any_value(rating_capacity) AS rating_kva,
                   count(*) AS valid_count
            FROM data GROUP BY site_alias, CAST(ts_aest AS DATE)
        ),
        above_253 AS (
            -- Everything Volt-Watt can act on (> 253 V). The conformance
            -- exposure is a subset of this (ceiling below 100%).
            SELECT * FROM data WHERE {curt_exposed}
        ),
        joined AS (
            SELECT e.*, u.uncurtailed_P,
                   {ceiling} AS max_P_volt_watt,
                   {curt_limit} AS max_P_curtailment,
                   {exposed} AS conf_exposed
            FROM above_253 e
            LEFT JOIN se_uncurtailedpv u
                   ON e.site_alias = u.site_alias AND e.ts_aest = u.ts_aest
        ),
        scored AS (
            SELECT *,
                   -- required response rate population (see docstring)
                   CASE WHEN conf_exposed
                         AND (uncurtailed_P > max_P_volt_watt OR P_kW > max_P_volt_watt)
                        THEN greatest(0, P_kW - max_P_volt_watt)
                        ELSE NULL END AS nonconformance_vwghi,
                   (conf_exposed AND uncurtailed_P > max_P_volt_watt) AS response_required,
                   (conf_exposed AND P_kW > max_P_volt_watt
                    AND uncurtailed_P > max_P_volt_watt) AS nonconformance_confirmed,
                   CASE WHEN uncurtailed_P > max_P_curtailment AND P_kW < max_P_curtailment
                        THEN uncurtailed_P - P_kW
                        ELSE NULL END AS curtailment_vwghi
            FROM joined
        )
        ,
        agg AS (
        SELECT site_alias,
               CAST(ts_aest AS DATE)                             AS day_aest,
               sum(P_kW) FILTER (WHERE conf_exposed)             AS P_kW_sum,
               count(*) FILTER (WHERE conf_exposed)              AS exposed_count,
               count(uncurtailed_P) FILTER (WHERE conf_exposed)  AS covered_count,
               count(*) FILTER (WHERE conf_exposed AND uncurtailed_P > max_P_volt_watt)
                                                                 AS supported_by_model_count,
               count(*) FILTER (WHERE response_required)         AS response_required_count,
               count(*) FILTER (WHERE nonconformance_confirmed)  AS nonconformance_confirmed_count,
               -- Required response rate denominator.
               count(nonconformance_vwghi)                       AS total_count,
               sum(nonconformance_vwghi)                         AS nonconformance_sum,
               sum(nonconformance_vwghi / nullif(rating_capacity, 0))
                                                                 AS nonconformance_pu_sum,
               count(*) FILTER (WHERE nonconformance_vwghi > 0)  AS nonconformance_count,
               -- Curtailment over every interval above 253 V (measured V).
               count(*)                                          AS curtailment_exposed_count,
               sum(curtailment_vwghi)                            AS curtailment_sum,
               count(*) FILTER (WHERE curtailment_vwghi > 0)     AS curtailment_count
        FROM scored
        GROUP BY site_alias, CAST(ts_aest AS DATE)
        )
        -- every valid site-day, so days without high voltage still count in
        -- the frequency denominator
        SELECT v.site_alias, v.is_three_phase, v.state, v.day_aest, v.rating_kva,
               v.valid_count,
               a.* EXCLUDE (site_alias, day_aest),
               '{config.rating_basis}' AS rating_basis
        FROM valid_days v
        LEFT JOIN agg a USING (site_alias, day_aest)
        """
    ).df()
    count_cols = [c for c in out.columns if c.endswith("_count")]
    out[count_cols] = out[count_cols].fillna(0).astype("int64")
    return out


def voltwatt_ghi_summary(
    site_day: pd.DataFrame, by_cohort: bool = True
) -> pd.DataFrame:
    """
    Fleet Volt-Watt headline rates (interval level) with the estimate coverage.

    * ``pct_required_response_fail``: failures / (estimate above the ceiling +
      failures); split into confirmed and measured-only.
    * ``pct_frequency_fail``: failures / every valid interval.
    * ``pct_covered``: share of exposed intervals with an estimate. Exposed
      intervals with no estimate and P at or below the ceiling are unknown and
      sit in neither the numerator nor the required-response denominator.
    """
    keys = ["is_three_phase"] if by_cohort else []
    rows = []
    for key, group in site_day.groupby(keys) if keys else [((), site_day)]:
        exposed = int(group.exposed_count.sum())
        denom = int(group.total_count.sum())
        required = int(group.response_required_count.sum())
        nonconf = int(group.nonconformance_count.sum())
        confirmed = int(group.nonconformance_confirmed_count.sum())
        valid = int(group.valid_count.sum())
        rows.append(
            {
                "cohort": ("three-phase" if key[0] else "single-phase")
                if keys
                else "all sites",
                "n_sites": group.site_alias.nunique(),
                "valid_intervals": valid,
                "exposed_intervals": exposed,
                "estimate_covered": int(group.covered_count.sum()),
                "pct_covered": _pct(group.covered_count.sum(), exposed),
                "response_required_intervals": required,
                "required_response_denominator": denom,
                "failures": nonconf,
                "fail_confirmed": confirmed,
                "fail_measured_only": nonconf - confirmed,
                "pct_required_response_fail": _pct(nonconf, denom),
                "pct_frequency_fail": _pct(nonconf, valid),
                "excess_kWh": round(
                    float(group.nonconformance_sum.sum()) * C.INTERVAL_H, 2
                ),
                "demonstrated_curtailment_intervals": int(
                    group.curtailment_count.sum()
                ),
                "demonstrated_curtailment_kWh": round(
                    float(group.curtailment_sum.sum()) * C.INTERVAL_H, 2
                ),
            }
        )
    return pd.DataFrame(rows)


def voltwatt_ghi_site_verdicts(site_day: pd.DataFrame, config=None) -> pd.DataFrame:
    """
    Volt-Watt HEADLINE verdicts per site (same 10% rule as Volt-VAr):

    * required response rate -> ``verdict`` / ``nonconf_fraction``: failures /
      (estimate above the ceiling + failures); "not assessable" below
      VW_MIN_RESPONSE_REQUIRED_INTERVALS intervals with the estimate above the
      ceiling. ``fail_confirmed`` / ``fail_measured_only`` split the failures.
    * non-conformance frequency -> ``frequency_verdict`` /
      ``frequency_fraction``: failures / every valid interval; "not
      assessable" below FREQUENCY_MIN_VALID_INTERVALS. Mostly-daylight OEM
      data make this read higher than Solar Analytics.
    """
    from bms_sa_review.shared.ciccada_config import CONFORMANCE

    config = (config or se_params.CONFIG).validate()
    site = site_day.groupby("site_alias", as_index=False).agg(
        is_three_phase=("is_three_phase", "first"),
        state=("state", "first"),
        exposed=("total_count", "sum"),
        response_required=("response_required_count", "sum"),
        nonconf=("nonconformance_count", "sum"),
        fail_confirmed=("nonconformance_confirmed_count", "sum"),
        valid=("valid_count", "sum"),
        excess_kW_sum=("nonconformance_sum", "sum"),
    )
    site["fail_measured_only"] = site.nonconf - site.fail_confirmed
    site["nonconf_fraction"] = _safe_fraction(site.nonconf, site.exposed)
    ok = site.response_required.where(
        site.response_required >= CONFORMANCE["VW_MIN_RESPONSE_REQUIRED_INTERVALS"], 0
    )
    site["verdict"] = _verdict(
        site.nonconf_fraction,
        ok,
        config.site_nonconf_threshold,
        empty_label="not assessable",
    )
    site["frequency_fraction"] = _safe_fraction(site.nonconf, site.valid)
    okf = site.valid.where(
        site.valid >= CONFORMANCE["FREQUENCY_MIN_VALID_INTERVALS"], 0
    )
    site["frequency_verdict"] = _verdict(
        site.frequency_fraction,
        okf,
        config.site_nonconf_threshold,
        empty_label="not assessable",
    )
    return site


def denominator_comparison(
    site_day: pd.DataFrame,
    mode: str = "voltvar",
    config=None,
    min_intervals: int = 1,
    metric: str = "required_response_rate",
) -> pd.DataFrame:
    """
    The same verdicts under both site-denominator conventions, side by side.

    Deliberately mirrors ``bms_sa_review.conformance_metrics.fleet_result``, which
    carries ``n_sites_contained_in_table`` and ``n_assessed_sites`` as separate
    fields for exactly this reason: a conformance percentage is meaningless
    without the population it was taken over, and the two populations here differ
    by a factor of three.

    ``pct_conformant_assessed`` is the number comparable to the Solar Analytics
    study. ``pct_conformant_all`` is the fleet-assurance number. Reporting either
    alone is defensible; reporting one while implying the other is not, which is
    why they are produced together and never separately.

    ``pct_excluded`` is the size of the gap -- the share of the cohort that was
    never tested at all. On Volt-Watt this fleet runs around 70%, so the two
    headlines differ by roughly 57 percentage points.
    """
    config = (config or se_params.CONFIG).validate()
    if mode not in ("voltvar", "voltwatt", "voltwatt_max_output"):
        raise ValueError(
            f"mode must be 'voltvar', 'voltwatt' or 'voltwatt_max_output', got {mode!r}"
        )
    if mode == "voltwatt" and not is_voltwatt_ghi_frame(site_day):
        mode = "voltwatt_max_output"  # basic frame: comparison metric
    h = headline_verdicts(site_day, mode, metric, config)
    verdicts = h.rename(columns={"fraction": "nonconf_fraction"})
    # "assessed" = the metric's own assessability (min_intervals can raise it)
    verdicts["assessable"] = verdicts.verdict.isin(["conformant", "non-conformant"]) & (
        verdicts.min_count.fillna(0) >= min_intervals
    )
    count_col = "assessable"
    excluded_label = "not assessable"
    denom_label = verdicts.denominator_label.iloc[0] if len(verdicts) else ""

    verdicts = verdicts.copy()
    verdicts["cohort"] = verdicts.is_three_phase.map(
        {True: "three-phase", False: "single-phase"}
    )

    rows = []
    groups = list(verdicts.groupby("cohort")) + [("all sites", verdicts)]
    for cohort, group in groups:
        in_table = len(group)
        assessed = group[group[count_col]]
        n_assessed = len(assessed)
        conf = int((assessed.verdict == "conformant").sum())
        nonconf = int((assessed.verdict == "non-conformant").sum())
        excluded = in_table - n_assessed
        rows.append(
            {
                "mode": "Volt-VAr" if mode == "voltvar" else "Volt-Watt",
                "metric": verdicts.metric.iloc[0] if len(verdicts) else metric,
                "cohort": cohort,
                "denominator_intervals": denom_label,
                "n_sites_in_table": in_table,
                "n_assessed_sites": n_assessed,
                f"n_{excluded_label.replace(' ', '_')}": excluded,
                "pct_excluded": _pct(excluded, in_table),
                # Milestone #3 / Solar Analytics convention: assessed sites only
                "pct_conformant_assessed": _pct(conf, n_assessed),
                "pct_nonconformant_assessed": _pct(nonconf, n_assessed),
                # fleet assurance: denominator = every site in the cohort
                "pct_conformant_all": _pct(conf, in_table),
                "pct_nonconformant_all": _pct(nonconf, in_table),
            }
        )
    return pd.DataFrame(rows)


def denominator_note(comparison: pd.DataFrame) -> None:
    """Print the reading of a ``denominator_comparison`` frame, in plain terms."""
    row = comparison[comparison.cohort == "all sites"].iloc[0]

    if row.pct_excluded < 0.05:
        print(f"{row['mode']}\n")
        print(
            f"  Every one of the {row.n_sites_in_table:,} sites has at least "
            f"{1:,} interval in the"
        )
        print(
            "  denominator, so 'assessed only' and 'whole cohort' are the same "
            "population"
        )
        print(f"  and both give {row.pct_conformant_assessed:.1f}% conformant.")
        print("\n  Worth stating explicitly rather than leaving implied: the choice")
        print("  of denominator matters only where many sites are not assessable.")
        return

    print(f"{row['mode']} — the same sites, two defensible denominators:\n")
    print(
        f"  assessed only : {row.pct_conformant_assessed:5.1f}% conformant "
        f"of {row.n_assessed_sites:,} tested sites"
    )
    print("                  -> comparable with the Solar Analytics study")
    print(
        f"  whole cohort  : {row.pct_conformant_all:5.1f}% conformant "
        f"of {row.n_sites_in_table:,} sites"
    )
    print(f"                  -> {row.pct_excluded:.1f}% were never tested at all\n")
    print("  Neither counts a never-tested site as conformant. Doing so would give")
    print(
        f"  {row.pct_conformant_all + row.pct_excluded:.1f}%, which would mostly "
        "measure the absence of exposure."
    )


#: The joint Volt-VAr x Volt-Watt outcome, over sites testable on BOTH.
JOINT_CLASSES = ("both conformant", "Volt-VAr only", "Volt-Watt only", "neither")

#: Sites that fall outside the both-testable population. Kept separate and never
#: merged into the four above: "not tested" is not a conformance result.
JOINT_UNTESTED = ("Volt-Watt not tested", "Volt-VAr not assessable", "neither tested")


def joint_site_verdicts(
    con,
    vvar_site_day: pd.DataFrame,
    vwatt_site_day: pd.DataFrame,
    config=None,
    metric: str = "required_response_rate",
) -> pd.DataFrame:
    """
    One row per site carrying BOTH verdicts, plus the joint class.

    The populations are not the same, and that governs the whole analysis. Every
    site in this fleet has capability-assessable Volt-VAr intervals, but only
    about 29% ever exceed 253 V, so a plain 2x2 of the two verdicts would be
    dominated by sites that were never asked the Volt-Watt question. "Conforms to
    Volt-VAr only" would then mostly mean "never tested on Volt-Watt", which is
    not a finding about inverters.

    So ``joint_class`` is defined only over sites testable on BOTH; everything
    else is labelled with one of ``JOINT_UNTESTED`` and excluded from the four-way
    comparison rather than quietly counted as conforming.

    Returns ``site_alias``, both verdicts, ``joint_class``, ``both_testable``, and
    the breakdown dimensions (cohort, state, capacity_band, postcode, s_99).
    """
    config = (config or se_params.CONFIG).validate()

    # Same headline metric on both functions. Pass the voltwatt_ghi_site_day
    # frame for the Volt-Watt headline; the basic frame falls back to the
    # maximum-output COMPARISON.
    vw_mode = (
        "voltwatt" if is_voltwatt_ghi_frame(vwatt_site_day) else "voltwatt_max_output"
    )
    vvar = headline_verdicts(vvar_site_day, "voltvar", metric, config)[
        ["site_alias", "verdict", "denominator", "fraction"]
    ].rename(
        columns={
            "verdict": "vvar_verdict",
            "denominator": "vvar_assessable",
            "fraction": "vvar_nonconf_frac",
        }
    )
    vwatt = headline_verdicts(vwatt_site_day, vw_mode, metric, config)[
        ["site_alias", "verdict", "denominator", "fraction"]
    ].rename(
        columns={
            "verdict": "vwatt_verdict",
            "denominator": "vwatt_exposed",
            "fraction": "vwatt_nonconf_frac",
        }
    )

    meta = con.execute(
        """
        SELECT s.site_alias, s.state, s.postcode, s.is_three_phase, c.s_99
        FROM se_site s LEFT JOIN se_site_capacity c USING (site_alias)
        """
    ).df()

    joint = meta.merge(vvar, on="site_alias", how="inner").merge(
        vwatt, on="site_alias", how="left"
    )
    joint["vwatt_verdict"] = joint.vwatt_verdict.fillna("not assessable")
    joint["metric"] = metric
    joint["vwatt_exposed"] = joint.vwatt_exposed.fillna(0)

    joint["cohort"] = joint.is_three_phase.map(
        {True: "three-phase", False: "single-phase"}
    )
    joint["capacity_band"] = pd.Categorical(
        pd.cut(joint.s_99, bins=CAPACITY_BANDS, labels=CAPACITY_LABELS, right=False),
        categories=CAPACITY_LABELS,
        ordered=True,
    )

    vvar_ok = joint.vvar_verdict == "conformant"
    vvar_tested = joint.vvar_verdict.isin(["conformant", "non-conformant"])
    vwatt_ok = joint.vwatt_verdict == "conformant"
    vwatt_tested = joint.vwatt_verdict.isin(["conformant", "non-conformant"])

    joint["both_testable"] = vvar_tested & vwatt_tested
    joint["joint_class"] = np.select(
        [
            joint.both_testable & vvar_ok & vwatt_ok,
            joint.both_testable & vvar_ok & ~vwatt_ok,
            joint.both_testable & ~vvar_ok & vwatt_ok,
            joint.both_testable & ~vvar_ok & ~vwatt_ok,
            vvar_tested & ~vwatt_tested,
            ~vvar_tested & vwatt_tested,
        ],
        list(JOINT_CLASSES) + ["Volt-Watt not tested", "Volt-VAr not assessable"],
        default="neither tested",
    )
    return joint


def joint_conformance_summary(joint: pd.DataFrame) -> pd.DataFrame:
    """Counts and shares for the four joint classes, over the testable population."""
    testable = joint[joint.both_testable]
    n = len(testable)
    rows = [
        {
            "joint_class": cls,
            "n_sites": int((testable.joint_class == cls).sum()),
            "pct_of_testable": _pct((testable.joint_class == cls).sum(), n),
        }
        for cls in JOINT_CLASSES
    ]

    out = pd.DataFrame(rows)
    excluded = joint[~joint.both_testable].joint_class.value_counts()
    print(f"Both-testable population: {n:,} of {len(joint):,} sites")
    for label, count in excluded.items():
        print(f"  excluded — {label}: {count:,}")
    print("\n  'Only one' is only meaningful inside the testable population. A site")
    print("  not assessable on Volt-Watt has no result to compare, and counting it")
    print("  as conforming would measure exposure rather than behaviour.")
    return out


def joint_breakdown(joint: pd.DataFrame, by: str = "cohort") -> pd.DataFrame:
    """Joint-class shares within each level of a breakdown dimension."""
    testable = joint[joint.both_testable]
    counts = (
        testable.groupby([by, "joint_class"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(JOINT_CLASSES), fill_value=0)
    )
    pct = (100 * counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)).round(1)
    pct.columns = [f"pct_{c.replace(' ', '_').replace('-', '_')}" for c in pct.columns]
    out = pct.reset_index()
    out.insert(1, "n_sites", counts.sum(axis=1).values)
    return out


def joint_independence(
    joint: pd.DataFrame, n_permutations: int = 4999, seed: int = 0
) -> dict:
    """
    Are the two failures independent, or does one predict the other?

    This is the question the cross-tab is really for. If Volt-VAr and Volt-Watt
    failures co-occur more than chance, the likely story is a per-inverter one --
    a commissioning or firmware state that disables both responses together. If
    they are independent, they are two separate settings that happen to be wrong
    in different populations, and the fixes differ.

    Reported as an odds ratio with a permutation p-value (shuffling one verdict
    against the other), which needs no distributional assumption and copes with
    the small cell counts this 2x2 usually has.

    OR > 1 -> failing one makes failing the other MORE likely.
    OR ~ 1 -> independent.
    """
    t = joint[joint.both_testable]
    vvar_fail = (t.vvar_verdict == "non-conformant").to_numpy()
    vwatt_fail = (t.vwatt_verdict == "non-conformant").to_numpy()

    a = int((vvar_fail & vwatt_fail).sum())  # both fail
    b = int((vvar_fail & ~vwatt_fail).sum())
    c = int((~vvar_fail & vwatt_fail).sum())
    d = int((~vvar_fail & ~vwatt_fail).sum())

    def _or(x, y):
        aa = float((x & y).sum())
        bb = float((x & ~y).sum())
        cc = float((~x & y).sum())
        dd = float((~x & ~y).sum())
        # Haldane-Anscombe correction so a zero cell does not make this infinite
        return ((aa + 0.5) * (dd + 0.5)) / ((bb + 0.5) * (cc + 0.5))

    observed = _or(vvar_fail, vwatt_fail)
    rng = np.random.default_rng(seed)
    null = np.array(
        [_or(vvar_fail, rng.permutation(vwatt_fail)) for _ in range(n_permutations)]
    )
    p = (1 + int((null >= observed).sum())) / (1 + len(null))

    smallest = min(a, b, c, d)
    reading = (
        "failures co-occur more than chance"
        if p < 0.05 and observed > 1
        else "failures co-occur LESS than chance"
        if p > 0.95
        else "no evidence against independence"
    )

    result = {
        "n_testable": len(t),
        "both_fail": a,
        "vvar_fail_only": b,
        "vwatt_fail_only": c,
        "neither_fails": d,
        "smallest_cell": smallest,
        "odds_ratio": round(observed, 3),
        "null_median_or": round(float(np.median(null)), 3),
        "p_value": round(p, 4),
        "reading": reading,
    }
    if smallest < 10:
        # An odds ratio resting on a handful of sites is arithmetic, not evidence.
        # The Haldane correction keeps it finite, which makes it look more solid
        # than it is -- say so rather than let the number travel on its own.
        result["reading"] = (
            f"UNRELIABLE — smallest cell is {smallest}. {reading}, but an odds "
            "ratio on this few sites is not evidence; treat as descriptive only."
        )
    return result


def conformance_funnel(
    vvar_site_day: pd.DataFrame, vwatt_site_day: pd.DataFrame
) -> pd.DataFrame:
    """
    Population attrition for both response modes, side by side.

    The point is the gap between *exposed* and *assessable*. A site can sit in the
    Volt-VAr voltage band all year and still never be assessable, because below
    20% of rated power Figure 2.1 sets no quantified minimum capability. Reporting
    a conformance rate without this table invites the reader to assume the
    denominator is the whole fleet.
    """
    rows = [
        {
            "mode": "Volt-VAr",
            "stage": "1. all cohort intervals",
            "n_intervals": int(vvar_site_day.all_intervals_count.sum()),
            "n_sites": vvar_site_day.site_alias.nunique(),
        },
        {
            "mode": "Volt-VAr",
            "stage": "2. voltage-exposed (V > 240)",
            "n_intervals": int(vvar_site_day.exposed_count.sum()),
            "n_sites": vvar_site_day.loc[
                vvar_site_day.exposed_count > 0, "site_alias"
            ].nunique(),
        },
        {
            "mode": "Volt-VAr",
            "stage": "3. required-response population (zone A + failing zone C)",
            # Must be assessable AND exposed -- capability_assessable alone is not
            # nested inside "exposed" (a site can be assessable at low voltage too),
            # so this stage has to be the AND of stages 2 and 3, not a raw
            # total_count, or the funnel can rise instead of narrowing.
            "n_intervals": int(vvar_site_day.assessable_exposed_count.sum()),
            "n_sites": vvar_site_day.loc[
                vvar_site_day.assessable_exposed_count > 0, "site_alias"
            ].nunique(),
        },
        {
            "mode": "Volt-Watt",
            "stage": "1. all cohort intervals",
            "n_intervals": int(vwatt_site_day.all_intervals_count.sum()),
            "n_sites": vwatt_site_day.site_alias.nunique(),
        },
        {
            "mode": "Volt-Watt",
            "stage": "2. voltage-exposed (V > 253)",
            "n_intervals": int(vwatt_site_day.total_count.sum()),
            "n_sites": vwatt_site_day.loc[
                vwatt_site_day.total_count > 0, "site_alias"
            ].nunique(),
        },
    ]
    return pd.DataFrame(rows)
