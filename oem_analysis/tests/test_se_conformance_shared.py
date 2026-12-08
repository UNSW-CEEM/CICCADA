"""
OEM Volt-VAr metrics use the shared rules: se_conformance.voltvar_zone_counts
(DuckDB, OEM conventions) must give the same counts as
bms_sa_review/shared/vvar_metrics on the same intervals, and its legacy columns
must equal the legacy path (voltvar_site_day).

Runs on a tiny invented store built in DuckDB (no real data). Needs
CICCADA_SE_DATA_ROOT set (any value) because se_config reads it at import.

Run:  pytest oem_analysis/tests/test_se_conformance_shared.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (_REPO_ROOT, _REPO_ROOT / "bms_sa_review"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("CICCADA_SE_DATA_ROOT", str(_REPO_ROOT / "_no_data"))

duckdb = pytest.importorskip("duckdb")

from shared.vvar_metrics import score_intervals, zone_counts  # noqa: E402

from oem_analysis.lib import se_conformance as SC  # noqa: E402
from oem_analysis.lib import se_params  # noqa: E402


def _fake_con(seed=3, n_sites=5, days=3):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-01-01", periods=288 * days, freq="5min")
    hour = t.hour + t.minute / 60
    rows, sites, caps = [], [], []
    for k in range(n_sites):
        alias = f"SITE{k:03d}"
        S = [5.0, 8.0, 10.0, 6.0, 5.0][k]
        sun = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None)
        awake = sun > 0.02  # daylight-only telemetry, as the OEM data
        v = 236 + 12 * sun + rng.normal(0, 2.5, len(t)) - 18 * (k == 3) * (hour < 9)
        p = S * sun * rng.uniform(0.5, 1.0, len(t))
        gain = [-1.0, 0.0, 0.6, -0.8, 0.2][k]
        q = gain * np.clip((v - 240) / 18, 0, 1) * 0.6 * S + rng.normal(
            0, 0.03 * S, len(t)
        )
        d = pd.DataFrame(
            {
                "site_alias": alias,
                "ts_aest": t,
                "dt_month": "2025-01",
                "P_kW": p,
                "Q_kvar": q,
                "V_mean": v,
                "V_max": v + 1,
                "derating_active": False,
            }
        )[awake]
        d.loc[d.sample(frac=0.01, random_state=k).index, "Q_kvar"] = np.nan
        rows.append(d)
        sites.append(
            {
                "site_alias": alias,
                "is_three_phase": k == 2,
                "state": "NSW",
                "n_days_observed": days,
                "has_night_generation_anomaly": False,
            }
        )
        caps.append({"site_alias": alias, "s_99": S, "s_95": S, "s_max": S})
    con = duckdb.connect()
    con.register("_i", pd.concat(rows, ignore_index=True))
    con.register("_s", pd.DataFrame(sites))
    con.register("_c", pd.DataFrame(caps))
    con.execute("CREATE VIEW se_interval AS SELECT * FROM _i")
    con.execute("CREATE VIEW se_site AS SELECT * FROM _s")
    con.execute("CREATE VIEW se_site_capacity AS SELECT * FROM _c")
    return con, pd.concat(rows, ignore_index=True), pd.DataFrame(caps)


# The scorer tests compare against the raw (unoriented) fake Q, so pin the
# orientation; the per-phase sign convention has its own test below.
CFG = se_params.CONFIG.with_changes(
    months=("2025-01",), reactive_orientation="as_delivered"
)


@pytest.mark.parametrize("tol", [0.0, 0.04])
def test_zone_counts_match_shared_python(tol):
    con, raw, caps = _fake_con()
    sql = SC.voltvar_zone_counts(con, CFG, tol=tol).set_index("site_alias").sort_index()
    df = raw.merge(caps[["site_alias", "s_99"]], on="site_alias").rename(
        columns={"V_mean": "V", "s_99": "s_rated"}
    )
    df["day"] = df.ts_aest.dt.date
    py = (
        zone_counts(score_intervals(df, tol=tol), by=["site_alias"])
        .set_index("site_alias")
        .sort_index()
    )
    cols = [c for c in py.columns if c.startswith("n_") and c in sql.columns]
    assert {
        "n_A_adverse",
        "n_B_voltage_deadband_violation",
        "n_days_A",
        "n_legacy_fail",
    } <= set(cols)
    pd.testing.assert_frame_equal(sql[cols].astype("int64"), py[cols].astype("int64"))


def test_site_day_path_equals_the_shared_zone_counts():
    """voltvar_site_day (verdicts, breakdowns, joint, funnel) feeds the two
    headline metrics: total_count = zone A + failing zone C (required response
    rate denominator), Q failure buckets = its numerator, zone_a_count = the
    assessability test, freq_fail_count = strict failures in any zone."""
    con, _, _ = _fake_con()
    zc = (
        SC.voltvar_zone_counts(con, CFG)
        .groupby("site_alias")
        .sum(numeric_only=True)
        .sort_index()
    )
    sd = (
        SC.voltvar_site_day(con, CFG)
        .groupby("site_alias")
        .sum(numeric_only=True)
        .sort_index()
    )
    red = ("adverse", "inactive", "significant_shortfall")
    fails = sd[
        ["Q_adverse_count", "Q_inactive_count", "Q_significant_shortfall_count"]
    ].sum(axis=1)
    want = sum(zc[f"n_{z}_{c}"] for z in "AC" for c in red)
    c_fail = sum(zc[f"n_C_{c}"] for c in red)
    assert (zc.n_A + c_fail == sd.total_count).all()
    assert (zc.n_A == sd.zone_a_count).all()
    assert (want == fails).all()
    strict = red + ("voltage_deadband_violation", "over_response")
    freq = sum(zc.get(f"n_{z}_{c}", 0) for z in "ABCD" for c in strict)
    assert (freq == sd.freq_fail_count).all()


def test_legacy_path_is_still_available():
    con, _, _ = _fake_con()
    zc = (
        SC.voltvar_zone_counts(con, CFG)
        .groupby("site_alias")
        .sum(numeric_only=True)
        .sort_index()
    )
    sql = SC.legacy_voltvar_interval_sql(CFG, se_params.PARAMS)
    leg = (
        con.execute(
            f"WITH s AS ({sql}) SELECT site_alias, sum(capability_assessable) AS n, "
            "sum(CASE WHEN Q_adverse > 0 OR Q_inactive > 0 OR Q_significant_shortfall > 0 "
            "THEN 1 ELSE 0 END) AS f FROM s GROUP BY 1 ORDER BY 1"
        )
        .df()
        .set_index("site_alias")
    )
    assert (zc.n_legacy_total == leg.n).all()
    assert (zc.n_legacy_fail == leg.f).all()


def test_metrics_report_coverage_and_tags():
    con, _, _ = _fake_con()
    m = SC.voltvar_metrics(con, CFG)
    assert m.coverage.between(0, 1).all() and m.coverage.median() < 0.8  # daylight only
    for metric in (
        "nonconformance_frequency",
        "required_response_rate",
        "legacy_conformance_rate",
    ):
        assert (
            m[f"{metric}_verdict"]
            .isin(["conformant", "non-conformant", "not assessable"])
            .all()
        )


def test_per_phase_sign_convention_flips_only_its_phase_type():
    """reactive_orientation='per_phase' multiplies Q by SINGLE_PHASE_CONVENTION
    for single-phase sites and THREE_PHASE_CONVENTION for three-phase sites."""
    from oem_analysis.config import se_config as C
    from oem_analysis.lib import se_contract as contract

    con, raw, _ = _fake_con()
    cfg = CFG.with_changes(reactive_orientation="per_phase")
    q = contract.q_expr(cfg, "i")
    got = con.execute(
        f"SELECT i.site_alias, i.ts_aest, i.Q_kvar AS q_raw, {q} AS q_or, s.is_three_phase "
        "FROM se_interval i JOIN se_site s USING (site_alias)"
    ).df()
    mult = got.is_three_phase.map(
        {True: C.THREE_PHASE_CONVENTION, False: C.SINGLE_PHASE_CONVENTION}
    )
    ok = got.q_raw.notna()
    assert (got.q_or[ok] == (got.q_raw * mult)[ok]).all() and got.q_or[~ok].isna().all()
