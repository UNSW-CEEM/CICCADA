"""
Example site-days for presentations (notebook 99). Local Solar Analytics store only.
==================================================================================

Finds, in one month of the local store, sites whose Volt-VAr behaviour
illustrates a point about the metrics, picks the most telling day for each, and
hands back the standard_plots frame with the site anonymised ("Site 1", ...).

Kinds (EXAMPLES): what each shows and how it is found. The focus is sites whose
TAGS differ between methods (conformant on one, non-conformant on another) and
sites whose failure shares differ a lot (e.g. 15% on one, 50% on another).
Every share is a failure share (non-conforming share of counted intervals).

Zones: A response required (P >= 20% and a response is required whatever the
measurement errors); B sufficient power, no response required; C low power, voltage exposed (P < 20%,
V < 220 or > 240 V); D low power, voltage deadband (P < 20%, 220-240 V).

Nothing is written to disk unless the caller saves a figure. Figures show no
site ID, location, network or equipment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EXAMPLES = {
    "m3_pass_rr_fail": "Conformant on Milestone #3, non-conformant on the required response rate",
    "m3_pass_freq_fail": "Conformant on Milestone #3, non-conformant on the non-conformance frequency",
    "m3_pass_both_fail": "Conformant on Milestone #3, non-conformant on both new metrics",
    "m3_fail_new_pass": "Non-conformant on Milestone #3, conformant on at least one new metric",
    "rate_gap": "Non-conformant on Milestone #3 and the required response rate, with a large "
    "gap between the two failure shares (e.g. 15% vs 50%)",
    "free_pass": "Free pass: almost never leaves 220-240 V; conformant on Milestone #3 "
    "and frequency without ever being asked to respond; not assessable on "
    "the required response rate",
    "clean": "Clean responder: conformant on all three metrics",
    "m3_circle": "Above 80% P: Milestone #3 reads Figure 2.1 as the circle sqrt(S^2 - P^2) at the "
    "measured P, so a high-P inverter that does not cut P to make room for Q passes; "
    "the new rules require the full curve (reactive power priority, Cl. 3.3.2.3)",
}
#: Extra kinds, not in the default loop: "volt_watt" (above 253 V, P >= 20%) and
#: "tolerance" (conformant everywhere with many voltage deadband intervals).
EXTRA_KINDS = ("volt_watt", "tolerance")
METRICS = (
    "milestone3_conformance_rate",
    "nonconformance_frequency",
    "required_response_rate",
)
#: Failure-share column per metric (all failure shares).
SHARE = {
    "milestone3_conformance_rate": "milestone3_nonconformance_rate",
    "nonconformance_frequency": "nonconformance_frequency",
    "required_response_rate": "required_response_nonconformance_rate",
}
V4_VW = 253.0
#: Minimum failure-share gap (percentage points) for "rate_gap".
MIN_GAP = 0.25


# ---------------------------------------------------------------------------
# 1. One month, every site: counts and the three metrics
# ---------------------------------------------------------------------------
def _with_retries(fn, *args, attempts=4, **kwargs):
    """Call fn, retrying on read errors (the local store mount is sometimes flaky)."""
    for k in range(attempts):
        try:
            return fn(*args, **kwargs)
        except (TypeError, ValueError, KeyError):
            raise  # code errors: never retry
        except Exception as exc:  # duckdb IO / buffer errors
            if k == attempts - 1:
                raise
            print(f"  retry {k + 1}: {str(exc)[:80]}")


def scan_month(
    month: str,
    tol: float | None = None,
    site_ids=None,
    n_parts: int = 4,
    cache_dir=None,
    **category_counts_options,
) -> pd.DataFrame:
    """
    One row per site: zone counts, all metrics and tags, failure-share gaps.

    Scans the local store in `n_parts` slices of sites (less memory). With
    `cache_dir` (keep it OUTSIDE the repository) the counts are saved as
    parquet and reused on the next run.
    """
    from pathlib import Path

    from shared.ciccada_config import CONFORMANCE
    from shared.vvar_metrics import conformance_metrics

    from standard_plots.lib import sources as S

    tol = CONFORMANCE["TOL_DEFAULT"] if tol is None else tol
    from shared.as4777_curves import default_vvar_tols

    p_tol_vvar, v_tol = default_vvar_tols(
        category_counts_options.get("p_tol_vvar"), category_counts_options.get("v_tol")
    )
    zone_rule = category_counts_options.get("zone_rule") or CONFORMANCE["ZONE_RULE"]
    category_counts_options.update(
        p_tol_vvar=p_tol_vvar, v_tol=v_tol, zone_rule=zone_rule
    )
    cache = None
    if cache_dir is not None:
        tag = (
            "all"
            if site_ids is None
            else f"n{len(site_ids)}_{sum(map(int, site_ids)) % 100000}"
        )
        tols = f"tol{int(round(tol * 100))}_p{int(round(p_tol_vvar * 100))}_v{int(round(v_tol * 1000))}_{zone_rule}"
        cache = Path(cache_dir) / f"site_examples_counts_{month}_{tols}_{tag}.parquet"
    counts = pd.read_parquet(cache) if cache is not None and cache.exists() else None
    if counts is not None and "n_m3_circle_pass" not in counts.columns:
        counts = None  # cache from an older version: rebuild
    if counts is None:
        if site_ids is None:
            meta = pd.read_parquet(S.local_store_dir() / "ami_site_metadata.parquet")
            site_ids = sorted(set(meta["site_id"].astype(int)))
        site_ids = sorted(map(int, site_ids))
        parts = [site_ids[i::n_parts] for i in range(n_parts)]
        counts = pd.concat(
            [
                _with_retries(
                    S.category_counts,
                    month,
                    tol=tol,
                    site_ids=ids,
                    **category_counts_options,
                )
                for ids in parts
                if ids
            ],
            ignore_index=True,
        )
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            counts.to_parquet(cache)
    m = conformance_metrics(counts)
    m["deadband_violations"] = m.get("n_B_voltage_deadband_violation", 0) + m.get(
        "n_D_voltage_deadband_violation", 0
    )
    m["deadband_violation_share"] = m["deadband_violations"] / m["n_valid"].where(
        m["n_valid"] > 0
    )
    m3 = m[SHARE["milestone3_conformance_rate"]]
    m["gap_rr_vs_m3"] = m[SHARE["required_response_rate"]] - m3
    m["gap_freq_vs_m3"] = m[SHARE["nonconformance_frequency"]] - m3
    return m


def tag_crosstab(
    m: pd.DataFrame,
    a: str = "milestone3_conformance_rate",
    b: str = "required_response_rate",
) -> pd.DataFrame:
    """Sites by tag under metric `a` (rows) and metric `b` (columns)."""
    return pd.crosstab(m[f"{a}_verdict"], m[f"{b}_verdict"], margins=True)


def candidates(m: pd.DataFrame, kind: str, n: int = 8) -> pd.DataFrame:
    """Sites that fit `kind`, most telling first."""
    t = {k: m[f"{k}_verdict"] for k in METRICS}
    ok = lambda k: t[k] == "conformant"  # noqa: E731
    bad = lambda k: t[k] == "non-conformant"  # noqa: E731
    na = lambda k: t[k] == "not assessable"  # noqa: E731
    enough = m["n_valid"] >= 0.8 * m.get("n_expected", m["n_valid"])
    M3, FQ, RR = METRICS
    if kind == "m3_pass_rr_fail":
        c = m[ok(M3) & bad(RR) & enough]
        return c.sort_values("gap_rr_vs_m3", ascending=False).head(n)
    if kind == "m3_pass_freq_fail":
        c = m[ok(M3) & bad(FQ) & ~bad(RR) & enough]
        return c.sort_values("gap_freq_vs_m3", ascending=False).head(n)
    if kind == "m3_pass_both_fail":
        c = m[ok(M3) & bad(FQ) & bad(RR) & enough]
        return c.sort_values(["gap_rr_vs_m3", "gap_freq_vs_m3"], ascending=False).head(
            n
        )
    if kind == "m3_fail_new_pass":
        c = m[bad(M3) & (ok(FQ) | ok(RR)) & enough]
        return c.sort_values("gap_rr_vs_m3", ascending=True).head(n)
    if kind == "rate_gap":
        c = m[bad(M3) & bad(RR) & (m["gap_rr_vs_m3"] >= MIN_GAP) & enough]
        mid = (m[SHARE[M3]] - 0.15).abs()  # prefer Milestone #3 near 15%
        return c.assign(_mid=mid).sort_values(["_mid"]).head(n).drop(columns="_mid")
    if kind == "m3_circle":
        # enough such intervals; prefer Milestone #3 conformant, then the largest share of the
        # zone A failures that Milestone #3 passes only because of the circle
        c = m[(m["n_m3_circle_pass"] >= 30) & enough]
        share = m["n_m3_circle_pass"] / m["fail_A"].where(m["fail_A"] > 0)
        return (
            c.assign(_ok=ok(M3), _s=share)
            .sort_values(["_ok", "_s"], ascending=False)
            .head(n)
            .drop(columns=["_ok", "_s"])
        )
    if kind == "free_pass":
        c = m[na(RR) & ok(M3) & ok(FQ) & enough & (m["n_legacy_total"] > 1000)]
        return c.sort_values(
            ["voltage_exposure", "n_legacy_total"], ascending=[True, False]
        ).head(n)
    if kind == "clean":
        c = m[ok(M3) & ok(RR) & ok(FQ) & enough]
        return c.sort_values("n_A", ascending=False).head(n)
    if kind == "tolerance":
        c = m[ok(M3) & ok(RR) & ok(FQ) & enough & (m["voltage_exposure"] >= 0.05)]
        dead = (m["n_B"] + m["n_D"]) / m["n_valid"].where(m["n_valid"] > 0)
        return (
            c.assign(_dead=dead)
            .sort_values("_dead", ascending=False)
            .head(n)
            .drop(columns="_dead")
        )
    if kind == "volt_watt":
        col = "vw_conformant" if "vw_conformant" in m.columns else "n_A"
        c = m[(m[col] > 0) & enough]
        return c.sort_values(col, ascending=False).head(n)
    raise ValueError(f"kind must be one of {sorted(EXAMPLES) + list(EXTRA_KINDS)}")


def browse(m: pd.DataFrame, kind: str, n: int = 10) -> pd.DataFrame:
    """Top candidates for `kind` with the three tags and failure shares (%), for choosing by eye."""
    c = candidates(m, kind, n)
    out = c[["site_id"]].copy()
    for k in METRICS:
        out[f"{k}_tag"] = c[f"{k}_verdict"]
        out[f"{SHARE[k]}_pct"] = (100 * c[SHARE[k]]).round(1)
    out["voltage_exposure_pct"] = (100 * c["voltage_exposure"]).round(1)
    out["n_A"] = c["n_A"]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. One site: its month, scored per interval, and the best day for `kind`
# ---------------------------------------------------------------------------
def site_month(site_id: int, month: str, tol: float | None = None):
    """(df, info, scored) for one site-month from the local store."""
    from standard_plots.lib import a_site_day as A
    from standard_plots.lib import sources as S

    df, info = S.load_month(int(site_id), month, "local")
    day = A.prepare(df, info["rating_kva"], info)
    vv = A.assess_voltvar(day, "nonconformance_frequency", tol)
    vv["V"] = day.v.to_numpy()
    vv["p_pct"] = day.p_pct.to_numpy()
    vv["date"] = vv.index.date.astype(str)
    return df, info, vv


def pick_day(vv: pd.DataFrame, kind: str) -> str | None:
    """The AEST date that best shows `kind` (None if none qualifies)."""
    from shared.ciccada_config import CONFORMANCE
    from shared.vvar_metrics import MILESTONE3_FAILURES, failure_categories

    v = vv[vv["valid"].astype(bool)].copy()
    v["new_fail"] = v["category"].isin(
        failure_categories(CONFORMANCE["FAILURE_DEFINITION_DEFAULT"])
    )
    v["m3_fail"] = v["milestone3_category"].isin(MILESTONE3_FAILURES)
    v["rr_fail"] = v["new_fail"] & v["zone"].isin(["A", "C"])
    g = v.groupby("date")
    nA = g.apply(lambda d: (d.zone == "A").sum())
    if kind in ("m3_pass_rr_fail", "rate_gap"):
        s = g["rr_fail"].sum().where(nA >= 6)
    elif kind == "m3_pass_freq_fail":
        s = g.apply(lambda d: (d.new_fail & ~d.m3_fail).sum())
    elif kind == "m3_pass_both_fail":
        s = g.apply(lambda d: (d.new_fail & ~d.m3_fail).sum() + d.rr_fail.sum()).where(
            nA >= 6
        )
    elif kind == "m3_fail_new_pass":
        s = g.apply(lambda d: (d.m3_fail & ~d.new_fail).sum() + d.m3_fail.sum() / 10)
    elif kind == "m3_circle":
        s = g.apply(
            lambda d: (
                (d.zone == "A")
                & (d.p_pct.abs() > 80)
                & d.new_fail
                & d.milestone3_category.isna()
            ).sum()
        )
    elif kind == "free_pass":
        s = g["p_pct"].sum()
    elif kind == "clean":
        s = nA
    elif kind == "tolerance":
        s = g.apply(lambda d: d.zone.isin(["B", "D"]).sum()).where(nA >= 6)
    elif kind == "volt_watt":
        s = g.apply(lambda d: ((d.V > V4_VW) & (d.p_pct >= 20)).sum())
    else:
        raise ValueError(kind)
    s = s.dropna()
    s = s[s > 0]
    return None if s.empty else str(s.idxmax())


def day_frame(df: pd.DataFrame, info: dict, date: str, label: str):
    """The tidy frame for one AEST date, with the site anonymised."""
    d = df[pd.to_datetime(df["t_aest"]).dt.date.astype(str) == date].copy()
    anon = {k: v for k, v in info.items() if k not in ("site", "label", "source")}
    anon.update(label=label, date=date, site={}, source="Solar Analytics (local store)")
    return d, anon


def mask_nights(df: pd.DataFrame, info: dict, threshold=0.01):
    """Only the intervals an inverter's own telemetry would report (P > 1% of rating)."""
    g = df.groupby("t_aest")["P_kw"].sum()
    awake = g[g > threshold * info["rating_kva"]].index
    return df[df["t_aest"].isin(awake)].copy()


def find_example(
    m: pd.DataFrame,
    kind: str,
    month: str,
    label: str,
    tol: float | None = None,
    n_try: int = 8,
    exclude=(),
) -> dict | None:
    """First candidate site (not in `exclude`) with a qualifying day: site, date, frames (anonymised)."""
    for site_id in candidates(m, kind, n_try + len(exclude))["site_id"]:
        if int(site_id) in set(map(int, exclude)):
            continue
        try:
            df, info, vv = site_month(site_id, month, tol)
        except (FileNotFoundError, ValueError):
            continue
        date = pick_day(vv, kind)
        if date is None:
            continue
        d, anon = day_frame(df, info, date, label)
        return {
            "kind": kind,
            "label": label,
            "site_id": int(site_id),
            "date": date,
            "day_df": d,
            "info": anon,
            "month_df": df,
            "month_info": {**anon, "date": month},
            "what": EXAMPLES.get(kind, kind),
        }
    return None


def summary(found: dict, m: pd.DataFrame) -> pd.DataFrame:
    """One row per example: label, kind, date, tags and failure shares (%) for the month (no ID)."""
    rows = []
    for ex in found.values():
        if ex is None:
            continue
        r = m.loc[m.site_id == ex["site_id"]].iloc[0]
        row = {"label": ex["label"], "kind": ex["kind"], "date": ex["date"]}
        for k in METRICS:
            row[f"{k}_tag"] = r[f"{k}_verdict"]
            row[f"{SHARE[k]}_pct"] = (
                round(100 * r[SHARE[k]], 1) if pd.notna(r[SHARE[k]]) else np.nan
            )
        row["voltage_exposure_pct"] = round(100 * r["voltage_exposure"], 1)
        rows.append(row)
    return pd.DataFrame(rows)
