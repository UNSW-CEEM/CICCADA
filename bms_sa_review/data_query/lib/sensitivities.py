"""
Volt-VAr sensitivity runs (notebook 06): how site verdicts change with the
measurement tolerances, the zone rule and the failure definition.

Every variant is a local scan of one month (standard_plots.lib.sources.
category_counts via site_examples.scan_month, cached OUTSIDE the repository).
The failure definition does not need a new scan: the zone x category counts
are the same, only the metric changes.

Every share is a failure share; verdicts use each metric's 10% rule.
No site IDs are printed by these helpers (tables are aggregated).
"""

from __future__ import annotations

import pandas as pd

#: Scan variants: name -> category_counts options (tol is the Q tolerance).
VARIANTS = {
    "Q only, zones by voltage": dict(
        tol=0.04, p_tol_vvar=0.0, v_tol=0.0, zone_rule="voltage"
    ),
    "Q only": dict(tol=0.04, p_tol_vvar=0.0, v_tol=0.0, zone_rule="band"),
    "Q + P": dict(tol=0.04, p_tol_vvar=0.04, v_tol=0.0, zone_rule="band"),
    "Q + V": dict(tol=0.04, p_tol_vvar=0.0, v_tol=0.01, zone_rule="band"),
    "Q + P + V (default)": dict(
        tol=0.04, p_tol_vvar=0.04, v_tol=0.01, zone_rule="band"
    ),
    "No tolerance": dict(tol=0.0, p_tol_vvar=0.0, v_tol=0.0, zone_rule="band"),
}
BASELINE = "Q only"
METRICS = (
    "required_response_rate",
    "nonconformance_frequency",
    "milestone3_conformance_rate",
)  # last one: comparison
DEFINITIONS = ("reduced", "strict", "literal")


def scan_variants(month, variants=None, site_ids=None, n_parts=8, cache_dir=None):
    """{variant: counts} for one month (counts as returned by category_counts)."""
    from bms_sa_review.data_query.lib.site_examples import scan_month

    out = {}
    for name, opts in (variants or VARIANTS).items():
        opts = dict(opts)
        tol = opts.pop("tol")
        print(f"{name}:")
        out[name] = scan_month(
            month,
            tol=tol,
            site_ids=site_ids,
            n_parts=n_parts,
            cache_dir=cache_dir,
            **opts,
        )
    return out


def verdicts(counts_by_variant, definitions=DEFINITIONS, metrics=METRICS):
    """Long table: variant x definition x site -> verdict per metric."""
    from shared.vvar_metrics import conformance_metrics, metric_columns

    rows = []
    for name, counts in counts_by_variant.items():
        n_cols = [c for c in counts.columns if c.startswith("n_")]
        base = counts[
            ["site_id"]
            + n_cols
            + [c for c in ("tol", "p_tol_vvar", "v_tol", "zone_rule") if c in counts]
        ]
        for fdef in definitions:
            m = conformance_metrics(base, failure_definition=fdef)
            v = m[["site_id"]].copy()
            for k in metrics:
                v[k] = m[metric_columns(k)["verdict"]]
            v["variant"], v["failure_definition"] = name, fdef
            rows.append(v)
    return pd.concat(rows, ignore_index=True)


def share_conformant(v):
    """% of assessable sites conformant, per variant x definition x metric."""
    out = {}
    for k in METRICS:
        g = v[v[k] != "not assessable"].groupby(["variant", "failure_definition"])[k]
        out[k] = g.apply(lambda s: 100 * (s == "conformant").mean()).round(1)
    t = pd.DataFrame(out)
    order = [x for x in VARIANTS if x in t.index.get_level_values(0)]
    return t.reindex(order, level=0)


def flip_table(v, metric, variant, baseline=BASELINE, failure_definition="reduced"):
    """Site counts: baseline verdict (rows) x variant verdict (columns)."""
    a = v[
        (v.variant == baseline) & (v.failure_definition == failure_definition)
    ].set_index("site_id")[metric]
    b = v[
        (v.variant == variant) & (v.failure_definition == failure_definition)
    ].set_index("site_id")[metric]
    t = pd.crosstab(a.rename(f"{baseline}"), b.rename(f"{variant}"), margins=True)
    return t


def flip_summary(v, baseline=BASELINE, failure_definition="reduced"):
    """Per variant and metric: sites that change verdict vs the baseline."""
    rows = []
    base = v[
        (v.variant == baseline) & (v.failure_definition == failure_definition)
    ].set_index("site_id")
    for name in v.variant.unique():
        if name == baseline:
            continue
        cur = v[
            (v.variant == name) & (v.failure_definition == failure_definition)
        ].set_index("site_id")
        for k in METRICS:
            a, b = base[k].align(cur[k], join="inner")
            both = (a != "not assessable") & (b != "not assessable")
            rows.append(
                {
                    "variant": name,
                    "metric": k,
                    "sites compared": int(both.sum()),
                    "non-conformant -> conformant": int(
                        ((a == "non-conformant") & (b == "conformant") & both).sum()
                    ),
                    "conformant -> non-conformant": int(
                        ((a == "conformant") & (b == "non-conformant") & both).sum()
                    ),
                    "assessability changed": int(
                        ((a == "not assessable") != (b == "not assessable")).sum()
                    ),
                }
            )
    t = pd.DataFrame(rows)
    t["% flipped"] = (
        100
        * (t["non-conformant -> conformant"] + t["conformant -> non-conformant"])
        / t["sites compared"].where(t["sites compared"] > 0)
    ).round(1)
    return t
