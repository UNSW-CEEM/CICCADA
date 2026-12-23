"""
Conformance and curtailment by site group (notebook 10).

Reads the pooled verdicts saved by notebook 09 (fleet.save_pooled: one row
per site over a period) and the site metadata, and counts conformant sites
of assessable sites per group, for each metric and estimate.

Groups (site_attributes):
    install_period   before / from the AS/NZS 4777.2:2020 date (18 Dec 2021,
                     when it became mandatory for new installations); the cut
                     date is a parameter
    install_year     PV install year
    manufacturer     de-identified code (OEM.csv key file, e.g. "M12")
    dnsp             de-identified code (DNSP.csv key file, e.g. "DNSP_3");
                     "DNSP unknown" where none is recorded
    state, cohort (1P / 3P), inverters (count), dc_ac_ratio (bands),
    ac_capacity (bands), residential (AC capacity up to 30 kW)

Names are never shown: manufacturer and DNSP are replaced with the codes of
the local key files (outside the repository; CICCADA_KEY_MAPPING_DIR), using
the shared ami_analysis mapping functions. A value missing from a key file
becomes "unmapped", never its name.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy
import pandas

from vv_vw_joint.lib import _paths  # noqa: F401  (puts bms_sa_review on sys.path)

#: AS/NZS 4777.2:2020 mandatory for new installations from this date.
INSTALL_CUTOFF = "2021-12-18"
#: Groups with fewer assessable sites than this are marked (shares unreliable).
MINIMUM_ASSESSABLE = 30
RESIDENTIAL_MAXIMUM_AC_KW = 30.0
DC_AC_BANDS = (0.0, 1.0, 1.1, 1.2, 1.3, numpy.inf)
AC_CAPACITY_BANDS = (0.0, 3.0, 5.0, 7.0, 10.0, 30.0, numpy.inf)

#: Verdict columns of the pooled site results, with readable names.
METRICS = {
    "volt_var_required_response_rate_verdict": "Volt-VAr, required response rate",
    "volt_var_conformance_frequency_verdict": "Volt-VAr, conformance frequency",
    "volt_watt_required_response_rate_verdict": "Volt-Watt, required response rate",
    "volt_watt_conformance_frequency_verdict": "Volt-Watt, conformance frequency",
    "volt_watt_required_response_rate_milestone3_tolerances_verdict": (
        "Volt-Watt, our counting on the Milestone #3 limit"
    ),
    "volt_watt_milestone3_verdict": "Volt-Watt, Milestone #3 (Milestone #3 rule)",
}
HEADLINE_METRICS = (
    "volt_var_required_response_rate_verdict",
    "volt_watt_required_response_rate_verdict",
)


def key_mapping_directory(directory=None) -> Path:
    """The local key-file folder (argument, or CICCADA_KEY_MAPPING_DIR)."""
    directory = directory or os.environ.get("CICCADA_KEY_MAPPING_DIR")
    if not directory:
        raise RuntimeError(
            "Set CICCADA_KEY_MAPPING_DIR (it is in the repository's .env) or pass "
            "key_directory: the folder holding DNSP.csv and OEM.csv."
        )
    return Path(directory)


def _coded(series: pandas.Series, mapping_file: Path, key: str, value: str):
    """Names -> codes with the shared functions; anything unmapped -> 'unmapped'."""
    from bms_sa_review.ami_analysis.lib import ami_filter

    mapping = ami_filter.build_key_mapping(
        pandas.read_csv(mapping_file), key_column=key, value_column=value
    )
    coded, unmapped = ami_filter.apply_key_mapping(series, mapping)
    # a missing value ("None") is labelled by the caller, not a mapping gap
    coded = coded.where(~coded.isin([v for v in unmapped if v != "None"]), "unmapped")
    unmapped = [value for value in unmapped if value != "None"]
    return coded, len(unmapped)


def site_attributes(
    site_ids=None,
    install_cutoff: str = INSTALL_CUTOFF,
    key_directory=None,
    cohorts: pandas.DataFrame | None = None,
) -> pandas.DataFrame:
    """
    One row per site with the grouping columns (see the module docstring),
    de-identified. cohorts: a table with site_id and cohort (the pooled site
    results have it) to add the cohort column.
    """
    from vv_vw_joint.lib import data

    metadata = data.site_metadata()
    if site_ids is not None:
        metadata = metadata.loc[metadata["site_id"].isin(set(site_ids))]
    metadata = metadata.reset_index(drop=True)
    directory = key_mapping_directory(key_directory)
    manufacturer, unmapped_manufacturers = _coded(
        metadata["manufacturer"], directory / "OEM.csv", "manufacturer", "m_id"
    )
    dnsp, unmapped_dnsp = _coded(
        metadata["dnsp_name"].where(metadata["dnsp_name"].notna(), None),
        directory / "DNSP.csv",
        "dnsp",
        "dnsp_id",
    )
    # "No DNSP recorded" is not a mapping gap: label it plainly.
    dnsp = dnsp.where(metadata["dnsp_name"].notna(), "DNSP unknown")
    if unmapped_manufacturers or unmapped_dnsp:
        print(
            f"Not in the key files (shown as 'unmapped'): {unmapped_manufacturers} "
            f"manufacturer value(s), {unmapped_dnsp} DNSP value(s)."
        )
    installed = pandas.to_datetime(metadata["pv_install_date"], errors="coerce")
    cutoff = pandas.Timestamp(install_cutoff)
    dc_ac = metadata["dc_capacity_kw"] / metadata["ac_capacity_kw"]
    attributes = pandas.DataFrame(
        {
            "site_id": metadata["site_id"].astype(int),
            "install_period": numpy.select(
                [installed.isna(), installed < cutoff],
                ["install date unknown", f"before {install_cutoff}"],
                default=f"from {install_cutoff}",
            ),
            "install_year": installed.dt.year.astype("Int64").astype(str),
            "manufacturer": manufacturer.to_numpy(),
            "dnsp": dnsp.to_numpy(),
            "state": metadata["state"].fillna("state unknown").to_numpy(),
            "inverters": metadata["inverter_count"].astype("Int64").astype(str),
            "dc_ac_ratio": pandas.cut(dc_ac, DC_AC_BANDS, right=False).astype(str),
            "ac_capacity": pandas.cut(
                metadata["ac_capacity_kw"], AC_CAPACITY_BANDS, right=True
            ).astype(str),
            "ac_capacity_kw": metadata["ac_capacity_kw"].to_numpy(dtype=float),
            "residential": numpy.where(
                metadata["ac_capacity_kw"] <= RESIDENTIAL_MAXIMUM_AC_KW,
                f"up to {RESIDENTIAL_MAXIMUM_AC_KW:g} kW",
                f"above {RESIDENTIAL_MAXIMUM_AC_KW:g} kW",
            ),
        }
    )
    if cohorts is not None:
        attributes = attributes.merge(
            cohorts[["site_id", "cohort"]].drop_duplicates("site_id"),
            on="site_id",
            how="left",
        )
    return attributes


def collapse_rare(
    attributes: pandas.DataFrame, column: str, minimum_sites: int, label: str = "other"
) -> pandas.DataFrame:
    """Values of `column` with fewer than minimum_sites sites become `label`."""
    attributes = attributes.copy()
    counts = attributes[column].value_counts()
    rare = counts.index[counts < minimum_sites]
    attributes.loc[attributes[column].isin(rare), column] = label
    return attributes


def conformance_by(
    site_results: pandas.DataFrame,
    attributes: pandas.DataFrame,
    by,
    metrics=HEADLINE_METRICS,
    minimum_assessable: int = MINIMUM_ASSESSABLE,
) -> pandas.DataFrame:
    """
    Per group: sites, then for each metric the assessable sites, the
    conformant sites and the conformant share (of assessable). A share whose
    group has fewer than minimum_assessable assessable sites is marked with
    '(few)' in the 'note' column of that metric. `by`: a column or a list.
    """
    by = [by] if isinstance(by, str) else list(by)
    overlap = [
        c for c in attributes.columns if c in site_results.columns and c != "site_id"
    ]
    joined = site_results.drop(columns=overlap).merge(
        attributes, on="site_id", how="left"
    )
    for column in by:
        joined[column] = joined[column].fillna("not in metadata")
    return _with_total(
        _conformance_table(joined, by, metrics, minimum_assessable),
        _conformance_table(
            joined.assign(**{c: "all sites" for c in by}),
            by,
            metrics,
            minimum_assessable,
        ),
    )


def _with_total(table: pandas.DataFrame, total: pandas.DataFrame) -> pandas.DataFrame:
    return pandas.concat([table, total])


def _conformance_table(joined, by, metrics, minimum_assessable) -> pandas.DataFrame:
    grouped = joined.groupby(by, dropna=False)
    table = grouped.size().rename("sites").to_frame()
    for metric in metrics:
        name = METRICS.get(metric, metric)
        verdict = joined[metric]
        assessable = verdict.isin(["conformant", "non-conformant"])
        counts = (
            joined.assign(assessable=assessable, conformant=verdict.eq("conformant"))
            .groupby(by, dropna=False)[["assessable", "conformant"]]
            .sum()
        )
        table[f"{name}: assessable"] = counts["assessable"]
        table[f"{name}: conformant"] = counts["conformant"]
        share = counts["conformant"] / counts["assessable"].where(
            counts["assessable"] > 0
        )
        table[f"{name}: conformant share"] = share.round(3)
        table[f"{name}: note"] = numpy.where(
            counts["assessable"] < minimum_assessable, "(few)", ""
        )
    return table


def compare_estimates(
    results_by_source: dict,
    attributes: pandas.DataFrame,
    by,
    metric: str = "volt_watt_required_response_rate_verdict",
    minimum_assessable: int = MINIMUM_ASSESSABLE,
) -> pandas.DataFrame:
    """One metric by group, side by side for each estimate ('conformant of assessable (share)')."""
    columns = {}
    for source, site_results in results_by_source.items():
        table = conformance_by(
            site_results, attributes, by, (metric,), minimum_assessable
        )
        name = METRICS.get(metric, metric)
        columns[source] = [
            f"{int(c)} of {int(a)} ({s:.0%}){' (few)' if note else ''}"
            if a
            else "none assessable"
            for c, a, s, note in zip(
                table[f"{name}: conformant"],
                table[f"{name}: assessable"],
                table[f"{name}: conformant share"].fillna(0),
                table[f"{name}: note"],
                strict=True,
            )
        ]
        index = table.index
    return pandas.DataFrame(columns, index=index)


def curtailment_by(
    site_curtailment: pandas.DataFrame, attributes: pandas.DataFrame, by
) -> pandas.DataFrame:
    """
    Curtailment by group (MWh; site_curtailment summed per site over the
    period, fleet.save_pooled), with kWh per site and the required
    curtailment as a share of the available energy. Only intervals with an
    estimate count (sites with an estimate are counted).
    """
    by = [by] if isinstance(by, str) else list(by)
    overlap = [
        c
        for c in attributes.columns
        if c in site_curtailment.columns and c != "site_id"
    ]
    joined = site_curtailment.drop(columns=overlap).merge(
        attributes, on="site_id", how="left"
    )
    for column in by:
        joined[column] = joined[column].fillna("not in metadata")
    return _with_total(
        _curtailment_table(joined, by),
        _curtailment_table(joined.assign(**{c: "all sites" for c in by}), by),
    )


def _curtailment_table(joined, by) -> pandas.DataFrame:
    grouped = joined.groupby(by, dropna=False)
    table = pandas.DataFrame(
        {
            "sites with an estimate": grouped["n_with_estimate"].apply(
                lambda counts: int((counts > 0).sum())
            ),
            "available (MWh)": grouped["available_energy"].sum() / 1000,
            "measured (MWh)": grouped["measured_energy"].sum() / 1000,
            "required curtailment (MWh)": grouped["joint_loss"].sum() / 1000,
            "  set by Volt-VAr (MWh)": grouped["binding_limit_volt_var_loss"].sum()
            / 1000,
            "  set by Volt-Watt (MWh)": grouped["binding_limit_volt_watt_loss"].sum()
            / 1000,
            "should have curtailed (MWh)": grouped[
                "should_have_curtailed_but_did_not"
            ].sum()
            / 1000,
        }
    )
    table["required curtailment per site (kWh)"] = (
        1000
        * table["required curtailment (MWh)"]
        / table["sites with an estimate"].where(table["sites with an estimate"] > 0)
    )
    table["required / available (%)"] = (
        100 * table["required curtailment (MWh)"] / table["available (MWh)"]
    )
    return table.round(3)


# ---------------------------------------------------------------------------
# Inputs for the standard plots (standard_plots/lib d_rates, f_curtailment)
# ---------------------------------------------------------------------------
#: Short labels for the figures.
SHORT_LABELS = {
    "volt_var_required_response_rate_verdict": "Volt-VAr",
    "volt_var_conformance_frequency_verdict": "Volt-VAr, frequency",
    "volt_watt_required_response_rate_verdict": "Volt-Watt",
    "volt_watt_conformance_frequency_verdict": "Volt-Watt, frequency",
    "volt_watt_required_response_rate_milestone3_tolerances_verdict": (
        "Volt-Watt, our counting on the Milestone #3 limit"
    ),
    "volt_watt_milestone3_verdict": "Volt-Watt, Milestone #3",
}


def rate_frame(
    results_by_source: dict,
    attributes: pandas.DataFrame,
    metrics=HEADLINE_METRICS,
) -> tuple[pandas.DataFrame, dict]:
    """
    One row per site for the family D plots (d_rates): a True / False / NA
    column per metric and estimate (True = conformant, NA = not assessable),
    named "<metric>__<estimate>", plus the group columns (install_year as a
    number). Returns (frame, labels) with readable labels for the columns.
    """
    frame = attributes.copy()
    frame["install_year"] = pandas.to_numeric(frame["install_year"], errors="coerce")
    labels = {}
    several = len(results_by_source) > 1
    for source, results in results_by_source.items():
        verdicts = results.set_index("site_id")
        for metric in metrics:
            column = f"{metric}__{source}"
            verdict = verdicts[metric].reindex(frame["site_id"]).to_numpy()
            frame[column] = pandas.array(
                [
                    True
                    if v == "conformant"
                    else False
                    if v == "non-conformant"
                    else None
                    for v in verdict
                ],
                dtype="boolean",
            )
            label = SHORT_LABELS.get(metric, metric)
            labels[column] = f"{label} ({source})" if several else label
    return frame, labels


def curtailment_frame(
    site_curtailment: pandas.DataFrame, attributes: pandas.DataFrame
) -> pandas.DataFrame:
    """
    One row per site for the family F plots (f_curtailment): voltvar_kwh and
    voltwatt_kwh (required curtailment by binding limit), generation_kwh
    (measured energy over the same intervals), plus the group columns.
    """
    energy = pandas.DataFrame(
        {
            "site_id": site_curtailment["site_id"].astype(int),
            "voltvar_kwh": site_curtailment["binding_limit_volt_var_loss"],
            "voltwatt_kwh": site_curtailment["binding_limit_volt_watt_loss"],
            "generation_kwh": site_curtailment["measured_energy"],
        }
    )
    overlap = [c for c in attributes.columns if c in energy.columns and c != "site_id"]
    return energy.merge(attributes.drop(columns=overlap), on="site_id", how="left")


#: Normalised curtailment measures (normalised_curtailment).
NORMALISED_MEASURES = {
    "share_of_available": (
        "required curtailment / available energy (%), same intervals: "
        "independent of size and of estimate coverage"
    ),
    "kwh_per_kw_year": (
        "required curtailment per kW of AC capacity per year (kWh/kW/yr), "
        "year = the site's months with data / 12; lower where the estimate "
        "covers fewer intervals"
    ),
    "kwh_per_site_year": "required curtailment per site per year (kWh/yr)",
}


def site_normalised_curtailment(
    site_curtailment: pandas.DataFrame, attributes: pandas.DataFrame
) -> pandas.DataFrame:
    """
    Per site: required curtailment (kWh, total and by binding limit) and the
    NORMALISED_MEASURES. Sites with no interval with an estimate get NaN.
    """
    table = site_curtailment[["site_id"]].astype({"site_id": int}).copy()
    with_estimate = site_curtailment["n_with_estimate"].to_numpy() > 0
    required = site_curtailment["joint_loss"].where(with_estimate)
    years = site_curtailment.get("months_with_data", pandas.Series(numpy.nan)) / 12.0
    capacity = (
        attributes.set_index("site_id")["ac_capacity_kw"]
        .reindex(table["site_id"])
        .to_numpy()
    )
    available = site_curtailment["available_energy"].where(with_estimate)
    table["required_kwh"] = required.to_numpy()
    table["volt_var_kwh"] = (
        site_curtailment["binding_limit_volt_var_loss"].where(with_estimate).to_numpy()
    )
    table["volt_watt_kwh"] = (
        site_curtailment["binding_limit_volt_watt_loss"].where(with_estimate).to_numpy()
    )
    table["available_kwh"] = available.to_numpy()
    table["share_of_available"] = (
        100 * required / available.where(available > 0)
    ).to_numpy()
    table["kwh_per_site_year"] = (required / years).to_numpy()
    table["kwh_per_kw_year"] = (required / years).to_numpy() / capacity
    overlap = [c for c in attributes.columns if c in table.columns and c != "site_id"]
    return table.merge(attributes.drop(columns=overlap), on="site_id", how="left")


def normalised_curtailment_by(site_table: pandas.DataFrame, by) -> pandas.DataFrame:
    """
    By group, from site_normalised_curtailment: sites with an estimate, share
    of them affected (any required curtailment), the pooled share of available
    energy (group total / group total), and the site distribution (mean,
    median, P90) of kWh/kW/yr. Curtailment is concentrated in few sites, so
    the median and P90 say more than the mean.
    """
    by = [by] if isinstance(by, str) else list(by)
    sites = site_table.loc[site_table["required_kwh"].notna()].copy()
    for column in by:
        sites[column] = sites[column].fillna("not in metadata")

    def summary(frame):
        grouped = frame.groupby(by, dropna=False)
        out = pandas.DataFrame(
            {
                "sites with an estimate": grouped.size(),
                "sites affected (%)": 100
                * grouped["required_kwh"].apply(lambda e: (e > 0).mean()),
                "required / available (%), pooled": 100
                * grouped["required_kwh"].sum()
                / grouped["available_kwh"].sum(),
                "  Volt-VAr share of it (%)": 100
                * grouped["volt_var_kwh"].sum()
                / grouped["required_kwh"].sum(),
                "kWh/kW/yr, mean": grouped["kwh_per_kw_year"].mean(),
                "kWh/kW/yr, median": grouped["kwh_per_kw_year"].median(),
                "kWh/kW/yr, P90": grouped["kwh_per_kw_year"].quantile(0.9),
                "kWh/kW/yr, P99": grouped["kwh_per_kw_year"].quantile(0.99),
            }
        )
        return out

    table = pandas.concat(
        [summary(sites), summary(sites.assign(**{c: "all sites" for c in by}))]
    )
    return table.round(3)
