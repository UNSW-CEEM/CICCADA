"""
Shared constants for CICCADA analysis modules.

These are standard-defined or project-wide values used by Volt-VAr, Volt-Watt, anti-islanding, sustained-operation, and future analysis modes.
These are refering to Australia A only for now.
"""

import pytz

# Database names
SA = "solar_analytics"  # legacy Hive tables
SAI = "solar_analytics_iceberg"  # primary Iceberg tables

# Timezone
# AEST = UTC+10, fixed, no DST. Solar physics doesn't observe daylight saving,
# and a fixed offset avoids the discontinuity at DST transitions.
FIXED_OFFSET = pytz.FixedOffset(600)  # AEST = UTC+10, no DST

# AS/NZS 4777.2:2020 Australia A set-points
AS4777 = {
    # Volt-Watt: 100% S_rated at/below V1, ramp to 20% at V2
    "VW": {
        "V1": 253.0,
        "V2": 260.0,
        "P1": 1.00,
        "P2": 0.20,
    },
    # Volt-VAr: +Q1 supplying <=V1, 0 across deadband V2..V3, -Q4 absorbing >=V4
    "VVAR": {
        "V1": 207.0,
        "V2": 220.0,
        "V3": 240.0,
        "V4": 258.0,
        "Q1": 0.44,  # fraction of S_rated, supplying
        "Q4": 0.60,  # fraction of S_rated, absorbing
    },
    # AS/NZS 4777.2:2020 Figure 2.1 minimum reactive-power capability.
    # P and Q are fractions of rated apparent power S_rated.
    # Below 20% S_rated the standard specifies no quantified minimum Q.
    # From >60% S_rated the inverter must operate down to PF 0.8.
    "QCAP": {
        "P_MIN": 0.20,
        "P_FLAT_MAX": 0.60,
        "Q_FLAT": 0.44,
        "PF_MIN": 0.80,
        "P_CIRCLE": 0.80,
    },
    # Volt-VAr Q_impact category thresholds (signed measured/required ratio).
    #   < thr1        : Q_adverse                 wrong direction
    #   thr1 .. thr2  : Q_inactive                no response
    #   thr2 .. thr3  : Q_significant_shortfall   responded, but far short
    #   thr3 .. thr4  : Q_near_conformant         near conformant
    #   > thr4        : Q_major_surplus           over-response
    #
    # R4 (RESOLVED in Stage 2): the two middle bands were named backwards in the
    # original (`Q_minor_deviation` held the 0.1-0.9 shortfall, `Q_major_deficit`
    # held the 0.9-1.1 near-conformant band). The _v2 tables use the corrected
    # names above. The thresholds themselves never changed.
    "QIMP": {"thr1": -0.1, "thr2": 0.1, "thr3": 0.9, "thr4": 1.1},
    "TOL_FRAC": 0.04,  # +/-4% of NAMEPLATE, applied additively in kW
    "SITE_CONF_THRESH": 0.10,  # site conformant if nonconf fraction <= 10%
    "PV_ACTIVE_FRAC": 0.16,  # 'solar generating' = P_pv > 16% S_rated
    "AI_V_BAND": (260, 265),  # anti-islanding / cease-generate voltage sweep
    "SUSTOP_V_BAND": (253, 258),  # sustained-operation voltage sweep
    "INTERVAL_H": 5 / 60,  # 5-min interval -> hours (kW sum -> kWh)
}

# ═══════════════════════════════════════════════════════════════════════════
# CONFORMANCE-METRIC OPTIONS (Volt-VAr zones, tolerance, metrics)
# ═══════════════════════════════════════════════════════════════════════════
CONFORMANCE = {
    # Table 2.5 measurement accuracy (AS/NZS 4777.2:2020, Cl. 2.13):
    #   Q and P: +/-4% of S_rated;  V: +/-1% of V_nominal (230 V -> 2.3 V).
    # For Volt-VAr all three are ON by default and widen the accepted band:
    #   V: the curve is evaluated over V +/- v_tol*V_NOMINAL; the lowest
    #      required response sets the lower edge, the highest the upper edge.
    #   P: the Figure 2.1 minimum capability is read at |P| - p_tol*S_rated,
    #      which can only lower the lower edge (20-24% P also drops to low
    #      power, zone C).
    #   Q: the lower edge moves down and the upper edge up by tol*S_rated.
    # Zones are always taken from the MEASURED V and P (except P tolerance,
    # see above). Each tolerance can only widen the band.
    # Q tol default 4% for EVERY dataset (incl. OEM inverter telemetry, for
    # now). 0.0 = literal reading. Any value in [0, 0.2] can be run locally;
    # TOL_OPTIONS are the values the Stage 2 (Athena) tables hold.
    "TOL_OPTIONS": (0.0, 0.04),
    "TOL_DEFAULT": 0.04,
    # Active-power tolerance: Volt-Watt ceiling + p_tol, and (when
    # APPLY_P_TOL_VVAR) the Volt-VAr capability read at |P| - p_tol.
    "P_TOL_DEFAULT": 0.04,
    "APPLY_P_TOL_VVAR": True,
    # Voltage tolerance (Volt-VAr and Volt-Watt), as a fraction of V_NOMINAL.
    "V_NOMINAL": 230.0,
    "V_TOL_DEFAULT": 0.01,
    # Volt-Watt: ceiling = curve at V - v_tol*V_NOMINAL, plus p_tol*S_rated.
    # Exposure follows ZONE_RULE ("band": the ceiling is below 100%, i.e. P is
    # limited whatever the measurement errors; "voltage": V > 253 V).
    "APPLY_V_TOL_VWATT": True,
    # Zone A (response required): "band" = sufficient power AND the accepted
    # band excludes zero (a response is required whatever the measurement
    # errors); "voltage" = sufficient power AND measured V outside 220-240 V
    # (the Stage 2 tables). See as4777_curves.vvar_zone.
    "ZONE_RULE": "band",
    # NOTE: the Stage 2 (Athena) zone tables were built with p_tol_vvar = 0
    # and v_tol = 0. Results read from them are labelled with those columns.
    # Valid interval: V, P, Q and S_rated present, 0 < V < 300 V.
    # Same voltage range as the original Volt-VAr build (voltage > 0 and voltage < 300).
    # Missing P or Q is DROPPED and counted (not scored as a pass, which a CASE ... ELSE 0 failure column does implicitly).
    "VALID_V_OPEN": (0.0, 300.0),
    "INTERVAL_MINUTES": 5,
    # Required response rate (option 3): a site/period is "not assessable" below these.
    # Lenient start values.
    # sensitivity planned.
    "MIN_ZONE_A_INTERVALS": 10,
    "MIN_ZONE_A_DAYS": 1,
    # Interval categories (see as4777_curves.vvar_category) that count as a failure.
    # "reduced" = adverse + inactive + significant shortfall (the site classification)
    #   PLUS voltage_deadband_violation (|Q| > tol while 220-240 V, zones B and D),
    #   which the current headline scores as a pass.
    # "strict" = reduced PLUS over_response (Q beyond the curve + tol).
    # "literal" = strict PLUS near_conformant: every interval outside the
    #   accepted band is a failure.
    "FAILURE_DEFINITIONS": {
        # reduced = adverse + inactive + significant shortfall (the failures of
        # the required response rate).
        "reduced": (
            "adverse",
            "inactive",
            "significant_shortfall",
        ),
        "strict": (
            "adverse",
            "inactive",
            "significant_shortfall",
            "voltage_deadband_violation",
            "over_response",
        ),
        "literal": (
            "adverse",
            "inactive",
            "significant_shortfall",
            "voltage_deadband_violation",
            "over_response",
            "near_conformant",
        ),
    },
    "FAILURE_DEFINITION_DEFAULT": "reduced",
    # Non-conformance frequency counts failures everywhere (incl. the voltage
    # deadband), so by default it uses "strict" (reduced + voltage deadband
    # violation + over-response). Its set is the UNION of this and the chosen
    # failure definition, so "literal" still widens it. None = same as the
    # failure definition.
    "FREQUENCY_FAILURE_DEFINITION": "strict",
    # Selectable outputs.
    # Non-conformance frequency: Which sites to fix first (operational view):
    ### Non-conformant intervals as a share of all daily intervals, counting failures anywhere: high or low voltage, deadband, and low power.
    ### Mainly for networks (but potentially also useful to OEMs and installers for targeting remote setting fixes).
    # Required response rate. Answering: Which inverters will respond when needed.
    ### Only intervals where the standard asks for a response and we can test it remotely (e.g. for Volt-VAr: P of at least 20% and voltage above 240 V or below 220 V).
    ### Deadband intervals are excluded (e.g. 220-240V for Volt-VAr).
    ### Low-power intervals are added only when they show a clear failure.
    ### Sites with too few of these intervals are reported as “not assessable” rather than as conformant.
    # legacy_conformance_rate = the Stage 2 / OEM headline used before the rework
    #   (P >= 20% at any voltage; voltage deadband intervals scored as passes).
    # milestone3_conformance_rate = the original build behind the published
    #   Milestone #3 results (all intervals; failures adverse + inactive +
    #   significant shortfall; larger-edge Q_impact; Figure 2.1 circle above 80% P).
    # HEADLINE METRICS (agreed 5 Dec 2026, for every dataset and notebook):
    #   required_response_rate and nonconformance_frequency. Everything else is
    #   a labelled comparison only (COMPARISON_METRICS).
    "METRICS": (
        "required_response_rate",
        "nonconformance_frequency",
    ),
    "COMPARISON_METRICS": (
        "legacy_conformance_rate",
        "milestone3_conformance_rate",
    ),
    "METRIC_DEFAULT": "required_response_rate",
    # Site tags (conformant / non-conformant / not assessable), one per metric.
    # A site is conformant if its non-conforming share <= the metric's threshold.
    "FREQUENCY_THRESHOLD": 0.10,  # same 10% rule as the original analysis
    "REQUIRED_RESPONSE_THRESHOLD": 0.10,
    "LEGACY_THRESHOLD": 0.10,
    "MILESTONE3_THRESHOLD": 0.10,  # the published Milestone #3 10% rule
    # Minimum valid intervals for a non-conformance frequency tag.
    # 0 = no minimum (matches the original analysis); raise for sensitivity.
    "FREQUENCY_MIN_VALID_INTERVALS": 288,  # one day of valid timestamps (5 Dec 2026)
    # Minimum P >= 20% intervals for a legacy tag (0 = none).
    "LEGACY_MIN_INTERVALS": 0,
    # VOLT-WATT (agreed 5 Dec 2026): the same two headline metrics.
    #   required response rate = P above the ceiling / (estimate above the
    #     ceiling + P above the ceiling with the estimate below or missing).
    #     "Estimate" = the Stage 1 GHI counterfactual (uncurtailed_P). Failures
    #     split into confirmed (estimate also above) and measured-only.
    #     Not assessable below VW_MIN_RESPONSE_REQUIRED_INTERVALS intervals with
    #     the estimate above the ceiling (the Volt-Watt "zone A").
    #   non-conformance frequency = P above the ceiling / every valid interval
    #     (any voltage, day and night); no estimate needed.
    #   Comparison only: "maximum_output" (P above the ceiling / exposed
    #     intervals, no sun test) and Milestone #3.
    "VW_METRICS": ("required_response_rate", "nonconformance_frequency"),
    "VW_COMPARISON_METRICS": ("maximum_output_rate", "milestone3_conformance_rate"),
    "VW_MIN_RESPONSE_REQUIRED_INTERVALS": 10,
}

# ═══════════════════════════════════════════════════════════════════════════
# TABLE NAMES. NOTE: ONLY place these are written down.
# ═══════════════════════════════════════════════════════════════════════════
#
# !! NOT ALL TABLES WERE REBUILT !!
##
# NOT rebuilt (still originals):
#     conformance_sust_op_3w
#     conformance_antiisland
#
# Those two are still queried by notebook 02. They therefore still carry the
# UTC date-extraction bug (R3/R9), avg(voltage) (R1), and no flex-export filter
# (R2). Any conformance rate drawn from them is NOT comparable to the Volt-VAr /
# Volt-Watt rates. `conformance_queries.table_provenance()` prints this warning
# so it cannot be forgotten mid-analysis.
#
TABLES = {
    # Stage 1 rebuilt
    "structured_data": "structured_data_v2_flex_included",
    "all_uncurtailedpv": "all_uncurtailedpv_v2_flex_included",
    # Stage 2 rebuilt
    "conformance_voltvar": "conformance_voltvar_v2_flex_included",
    "conformance_voltwatt": "conformance_voltwatt_v2_flex_included",
    "conformance_voltwattghi": "conformance_voltwattghi_v2_flex_included",
    # Stage 2 new (phase 5): Volt-VAr zone x category counts for the three
    # metrics, both tolerances (build_conformance_voltvar_zones.py)
    # Flex-export sites REMOVED here (flex_selection="exclude"), unlike the
    # *_flex_included tables above; the original Volt-VAr build kept them.
    "conformance_voltvar_zones": "conformance_voltvar_zones_v2",
    # NOT rebuilt. legacy, use with care
    "conformance_sust_op_3w": "conformance_sust_op_3w",
    "conformance_antiisland": "conformance_antiisland",
}

# Which of the above are rebuilt. Drives the provenance warning.
REBUILT = {
    "structured_data",
    "all_uncurtailedpv",
    "conformance_voltvar",
    "conformance_voltwatt",
    "conformance_voltwattghi",
    "conformance_voltvar_zones",
}

# Flip the whole analysis back to originals for an A/B comparison.
TABLES_LEGACY = {k: k for k in TABLES}

# The agreed rules (Q, P, V tolerances; zone rule "band"; Volt-Watt ceiling
# at V - V tol + P tol, exposure = ceiling below 100%). Built by the Stage 2
# builders with RULES_ALL_TOLERANCES into NEW *_all_tolerances tables: the _v2 tables and the originals
# are never written. Use: AnalysisConfig(tables=dict(TABLES_ALL_TOLERANCES)).
TABLES_ALL_TOLERANCES = {
    **TABLES,
    "conformance_voltvar_zones": "conformance_voltvar_zones_all_tolerances",
    "conformance_voltwatt": "conformance_voltwatt_all_tolerances_flex_included",
    "conformance_voltwattghi": "conformance_voltwattghi_all_tolerances_flex_included",
}
