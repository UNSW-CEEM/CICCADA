"""
Available-power estimate from the BoM irradiance and each site's fitted
orientation: the pvlib pilot, step 2 (notebooks 06 and 07).
==============================================================================

For every site fitted in notebook 05 (lib/orientation.py) and every 5-minute
interval of an AEST month:

    available power (kW) = G_POA / 1000 W/m2 x C_eff

with G_POA the plane-of-array irradiance from the BoM GHI, DNI and DHI at the
site's grid point (Perez-Driesse transposition, the sun position at the site;
orientation.transposition_inputs and plane_of_array), and the fitted tilt,
azimuth and effective capacity C_eff. The same power model as the fit
(Huang et al. 2027, Eq. 4): no temperature or clipping term.

BoM is 10-minute. Default ("repeat"): each reading also fills the next
5-minute slot, as the Stage 1 pipeline does; "interpolate" (linear, within a
gap of at most 10 minutes) is the sensitivity. Intervals without BoM data
(night, gaps) have no estimate.

Filters (EstimateFilters; decided 21 Dec 2026, see the project note
"pvlib_estimate_filters_rationale"). The headline keeps the counterparts of
three Stage 1 rules, the ones about the site, the sun and the sky:
    1.  site quality gate: MAPE < 50% (Milestone #3 threshold), computed on the
        month's intervals where nothing limits P and measured P >= 20% of the
        rating (his MAPE population);
    3a. clear-sky estimate (pvlib clear sky, the site's fitted orientation and
        C_eff) above 20% of the rating (his "P_kw_norm_cs > 0.2");
    3b. BoM GHI > 50 W/m2 (his "GHI > 50").
and leaves out the two that select on measured P (3c "P_kw_norm > 0.05",
3d "P_kw_norm <= P_kw_norm_cs"): they select intervals on the outcome being
assessed. Both are available for the sensitivity STAGE1_RULES only.
CLEAR_INTERVALS adds a per-reading BoM direct fraction >= 0.6 (sensitivity).

Two versions are saved through estimate.register_estimate_file, so every
pipeline run can use them by name (estimate_source=...):
    "<name>_raw"  the model as it is, on the eligible intervals: judges accuracy;
    "<name>"      floored at the measured active power where there is one, as
                  the Stage 1 estimate is: used in the assessment (available
                  power is never below what was produced).
Headline name: "pvlib_bom". Not capped at the rating here: the curtailment
code caps every source and reports the part above the rating as clipping (D3).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy
import pandas

from vv_vw_joint.lib import estimate, irradiance, orientation

SOURCE = "pvlib_bom"
RAW_SOURCE = "pvlib_bom_raw"
FILL_METHODS = ("repeat", "interpolate")

#: (ours) intervals where nothing should hold the inverter's output below the
#: available power, used to judge accuracy: valid, voltage below 253 V (the
#: Volt-Watt curve starts there), active power above 0 and below 80% of the rating (no power
#: circle limit or clipping).
UNCONSTRAINED_MAXIMUM_VOLTAGE = 253.0  # was 250 V until 21 Dec 2026
UNCONSTRAINED_MAXIMUM_RATING_SHARE = 0.8


@dataclass(frozen=True)
class EstimateFilters:
    """Which intervals and sites get a pvlib estimate (None = filter off)."""

    # 1. site quality gate (Milestone #3: MAPE < 50% on held-out days)
    site_mape_maximum: float | None = 50.0
    mape_minimum_measured_share: float = 0.20  # his MAPE population: actual_norm > 0.2
    mape_minimum_intervals: int = 100  # (ours) fewer: the site is not gated in
    exclude_fit_flags: tuple[
        str, ...
    ] = ()  # orientation flags that also exclude a site
    # 3a. clear-sky estimate above this share of the rating (his P_kw_norm_cs > 0.2)
    minimum_clear_sky_share: float | None = 0.20
    # 3b. BoM GHI above this (W/m2) (his GHI > 50)
    minimum_ghi: float | None = 50.0
    # sensitivities only: rules that select on the measured power
    minimum_measured_share: float | None = None  # 3c (his P_kw_norm > 0.05)
    measured_not_above_clear_sky: bool = False  # 3d (his P_kw_norm <= P_kw_norm_cs)
    # sensitivity only: clear readings (per 10-minute BoM reading)
    minimum_direct_fraction: float | None = None

    def with_changes(self, **changes) -> EstimateFilters:
        return replace(self, **changes)

    def describe(self) -> dict:
        return asdict(self)


HEADLINE = EstimateFilters()
NO_FILTERS = EstimateFilters(
    site_mape_maximum=None, minimum_clear_sky_share=None, minimum_ghi=None
)
STAGE1_RULES = HEADLINE.with_changes(
    minimum_measured_share=0.05, measured_not_above_clear_sky=True
)
CLEAR_INTERVALS = HEADLINE.with_changes(minimum_direct_fraction=0.6)

#: Estimate names for the standard filter sets (notebook 07).
VARIANTS = {
    "pvlib_bom": HEADLINE,
    "pvlib_bom_stage1_rules": STAGE1_RULES,
    "pvlib_bom_clear_intervals": CLEAR_INTERVALS,
    "pvlib_bom_no_filters": NO_FILTERS,
}


# ---------------------------------------------------------------------------
# 1. Irradiance at 5 minutes
# ---------------------------------------------------------------------------
def five_minute_irradiance(
    bom_point: pandas.DataFrame, method: str = "repeat"
) -> pandas.DataFrame:
    """
    BoM rows of ONE grid point (irradiance.read_bom) -> GHI, DNI, DHI and the
    direct fraction on 5-minute AEST timestamps (index t_aest), filled by `method`.
    """
    if method not in FILL_METHODS:
        raise ValueError(f"method must be one of {FILL_METHODS}")
    columns = {
        "surface_global_irradiance": "ghi",
        "direct_normal_irradiance": "dni",
        "surface_diffuse_irradiance": "dhi",
    }
    readings = (
        bom_point.drop_duplicates("t_aest")
        .set_index("t_aest")[list(columns)]
        .rename(columns=columns)
        .sort_index()
    )
    if "direct_horizontal_irradiance" in bom_point:
        direct = bom_point.drop_duplicates("t_aest").set_index("t_aest")[
            "direct_horizontal_irradiance"
        ]
        readings["direct_fraction"] = direct.reindex(readings.index) / readings[
            "ghi"
        ].where(readings["ghi"] > 0)
    if readings.empty:
        return readings
    if method == "repeat":
        shifted = readings.copy()
        shifted.index = shifted.index + pandas.Timedelta(minutes=5)
        filled = pandas.concat([readings, shifted])
        return filled[~filled.index.duplicated(keep="first")].sort_index()
    grid = pandas.date_range(readings.index.min(), readings.index.max(), freq="5min")
    expanded = readings.reindex(grid)
    interpolated = expanded.interpolate(method="time", limit=1, limit_area="inside")
    # only fill a slot between two readings 10 minutes apart
    previous = pandas.Series(readings.index, index=readings.index).reindex(grid).ffill()
    following = (
        pandas.Series(readings.index, index=readings.index).reindex(grid).bfill()
    )
    ok = (following - previous) <= pandas.Timedelta(minutes=10)
    interpolated[~ok.to_numpy()] = numpy.nan
    interpolated.index.name = "t_aest"
    return interpolated.dropna(how="all", subset=["ghi", "dni", "dhi"])


# ---------------------------------------------------------------------------
# 2. The estimate for one site and for a month (all intervals, with the
#    quantities the filters need)
# ---------------------------------------------------------------------------
DETAIL_COLUMNS = [
    "site_id",
    "t_aest",
    "available_power_estimate",
    "clear_sky_estimate",
    "ghi",
    "direct_fraction",
]


def site_estimate(
    fit: dict,
    site: dict,
    bom_point: pandas.DataFrame,
    method: str = "repeat",
    albedo: float = orientation.PAPER.albedo,
) -> pandas.DataFrame:
    """
    Estimate (kW) for one fitted site, on every interval with BoM data
    (DETAIL_COLUMNS): the BoM-sky estimate, the pvlib clear-sky estimate with
    the same orientation and C_eff (filter 3a), the BoM GHI (3b) and direct
    fraction (clear-interval sensitivity).
    """
    import pvlib

    irradiance_5min = five_minute_irradiance(bom_point, method).dropna(
        subset=["ghi", "dni", "dhi"]
    )
    if irradiance_5min.empty:
        return pandas.DataFrame(columns=DETAIL_COLUMNS)
    instants = pandas.DatetimeIndex(irradiance_5min.index).tz_localize(
        orientation.AEST_TIMEZONE
    )
    latitude, longitude = float(site["site_latitude"]), float(site["site_longitude"])
    altitude = pvlib.location.lookup_altitude(latitude, longitude)
    location = pvlib.location.Location(
        latitude, longitude, tz=orientation.AEST_TIMEZONE, altitude=altitude
    )
    position = location.get_solarposition(instants)
    clear = location.get_clearsky(instants, model="ineichen", solar_position=position)
    scale = fit["effective_capacity_kw"] / 1000.0
    estimates = {}
    for name, (ghi, dni, dhi) in {
        "available_power_estimate": (
            irradiance_5min["ghi"],
            irradiance_5min["dni"],
            irradiance_5min["dhi"],
        ),
        "clear_sky_estimate": (clear["ghi"], clear["dni"], clear["dhi"]),
    }.items():
        inputs = orientation.transposition_inputs(instants, ghi, dni, dhi, position)
        plane = orientation.plane_of_array(inputs, fit["tilt"], fit["azimuth"], albedo)
        estimates[name] = numpy.maximum(plane, 0.0) * scale
    return pandas.DataFrame(
        {
            "site_id": int(fit["site_id"]),
            "t_aest": irradiance_5min.index.to_numpy(),
            **estimates,
            "ghi": irradiance_5min["ghi"].to_numpy(),
            "direct_fraction": irradiance_5min.get(
                "direct_fraction", pandas.Series(numpy.nan, index=irradiance_5min.index)
            ).to_numpy(),
        }
    )


def month_estimate(
    month: str,
    fits: pandas.DataFrame,
    grid: pandas.DataFrame,
    method: str = "repeat",
    albedo: float = orientation.PAPER.albedo,
) -> pandas.DataFrame:
    """
    The estimate on every interval with BoM data (DETAIL_COLUMNS, no filters)
    for every fitted site (fit_status == "fitted") for one AEST month, from the
    BoM cache. Sites whose grid point has no cached BoM rows get no estimate.
    """
    start = pandas.Timestamp(f"{month}-01")
    end = start + pandas.offsets.MonthBegin(1)
    fitted = fits.loc[fits["fit_status"] == "fitted"]
    sites = grid.set_index("site_id")
    points = irradiance.unique_points(grid.loc[grid["site_id"].isin(fitted["site_id"])])
    bom = irradiance.read_bom(points, start, end)
    parts = []
    for fit in fitted.to_dict("records"):
        site = sites.loc[fit["site_id"]]
        at_point = bom.loc[
            (bom["latitude"] - site["bom_latitude"]).abs().lt(1e-6)
            & (bom["longitude"] - site["bom_longitude"]).abs().lt(1e-6)
        ]
        if at_point.empty:
            continue
        parts.append(site_estimate(fit, site.to_dict(), at_point, method, albedo))
    if not parts:
        return pandas.DataFrame(columns=DETAIL_COLUMNS)
    result = pandas.concat(parts, ignore_index=True)
    result = result.loc[(result["t_aest"] >= start) & (result["t_aest"] < end)]
    return result.sort_values(["site_id", "t_aest"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Filters
# ---------------------------------------------------------------------------
def _with_measurements(detail: pandas.DataFrame, intervals: pandas.DataFrame):
    columns = [
        "site_id",
        "t_aest",
        "active_power",
        "voltage",
        "rating",
        "all_circuits_present",
    ]
    return detail.merge(intervals[columns], on=["site_id", "t_aest"], how="left")


def site_quality_gate(
    detail: pandas.DataFrame,
    intervals: pandas.DataFrame,
    filters: EstimateFilters = HEADLINE,
    fits: pandas.DataFrame | None = None,
) -> pandas.DataFrame:
    """
    Filter 1, per site: MAPE (%) of the estimate against measured P on the
    month's intervals where nothing limits P (unconstrained), that pass the
    sun and sky filters (3a, 3b) and where measured P >= the MAPE share of the
    rating (Milestone #3 population). A site passes when its MAPE is below the
    maximum, it has enough such intervals, and it carries none of the
    excluded fit flags.
    """
    joined = _with_measurements(detail, intervals)
    population = unconstrained(joined) & (
        joined["active_power"] >= filters.mape_minimum_measured_share * joined["rating"]
    )
    population &= _sun_and_sky(joined, filters)
    judged = joined.loc[population]
    relative = (
        judged["available_power_estimate"] - judged["active_power"]
    ).abs() / judged["active_power"]
    table = (
        judged.assign(relative_error=relative)
        .groupby("site_id")
        .agg(
            mape_intervals=("relative_error", "size"),
            mape_percent=("relative_error", lambda values: 100 * values.mean()),
        )
        .reindex(sorted(detail["site_id"].unique()))
    )
    table["mape_intervals"] = table["mape_intervals"].fillna(0).astype(int)
    enough = table["mape_intervals"] >= filters.mape_minimum_intervals
    if filters.site_mape_maximum is None:
        passes = pandas.Series(True, index=table.index)
    else:
        passes = enough & (table["mape_percent"] < filters.site_mape_maximum)
    flagged = pandas.Series(False, index=table.index)
    if filters.exclude_fit_flags and fits is not None:
        site_flags = fits.set_index("site_id")["flags"].reindex(table.index).fillna("")
        for flag in filters.exclude_fit_flags:
            flagged |= site_flags.str.contains(flag, regex=False)
    table["passes_gate"] = passes & ~flagged
    table["gate_reason"] = numpy.select(
        [
            flagged.to_numpy(),
            (filters.site_mape_maximum is not None) & ~enough.to_numpy(),
            ~passes.to_numpy(),
        ],
        [
            "excluded fit flag",
            "too few intervals for the MAPE",
            "MAPE above the maximum",
        ],
        default="passes",
    )
    return table.reset_index()


def _sun_and_sky(joined: pandas.DataFrame, filters: EstimateFilters) -> pandas.Series:
    """Filters 3a and 3b (and the clear-interval sensitivity), per interval."""
    keep = pandas.Series(True, index=joined.index)
    if filters.minimum_clear_sky_share is not None:
        keep &= joined["clear_sky_estimate"] > (
            filters.minimum_clear_sky_share * joined["rating"]
        )
    if filters.minimum_ghi is not None:
        keep &= joined["ghi"] > filters.minimum_ghi
    if filters.minimum_direct_fraction is not None:
        keep &= joined["direct_fraction"] >= filters.minimum_direct_fraction
    return keep.fillna(False)


def eligible_intervals(
    detail: pandas.DataFrame,
    intervals: pandas.DataFrame,
    gate: pandas.DataFrame,
    filters: EstimateFilters = HEADLINE,
) -> pandas.DataFrame:
    """
    The detail rows that keep an estimate, with one column per filter saying
    whether the row passed it (for the summary of what each filter removed).
    """
    joined = _with_measurements(detail, intervals)
    passed = {
        "passes_site_gate": joined["site_id"].isin(
            gate.loc[gate["passes_gate"], "site_id"]
        ),
        "passes_clear_sky_share": (
            _sun_and_sky(
                joined,
                EstimateFilters(
                    site_mape_maximum=None,
                    minimum_clear_sky_share=filters.minimum_clear_sky_share,
                    minimum_ghi=None,
                ),
            )
        ),
        "passes_ghi": _sun_and_sky(
            joined,
            EstimateFilters(
                site_mape_maximum=None,
                minimum_clear_sky_share=None,
                minimum_ghi=filters.minimum_ghi,
            ),
        ),
        "passes_direct_fraction": _sun_and_sky(
            joined,
            EstimateFilters(
                site_mape_maximum=None,
                minimum_clear_sky_share=None,
                minimum_ghi=None,
                minimum_direct_fraction=filters.minimum_direct_fraction,
            ),
        ),
    }
    measured = joined["active_power"].where(joined["all_circuits_present"])
    passed["passes_measured_share"] = (
        (measured > filters.minimum_measured_share * joined["rating"]).fillna(False)
        if filters.minimum_measured_share is not None
        else pandas.Series(True, index=joined.index)
    )
    passed["passes_measured_not_above_clear_sky"] = (
        (measured <= joined["clear_sky_estimate"]).fillna(False)
        if filters.measured_not_above_clear_sky
        else pandas.Series(True, index=joined.index)
    )
    table = joined[DETAIL_COLUMNS].assign(**passed)
    table["eligible"] = numpy.logical_and.reduce([table[name] for name in passed])
    return table


def filter_summary(table: pandas.DataFrame) -> pandas.DataFrame:
    """Share of the estimate's intervals each filter removes, alone and together."""
    rows = [
        {
            "filter": name.removeprefix("passes_").replace("_", " "),
            "intervals removed": int((~table[name]).sum()),
            "share removed": float((~table[name]).mean()),
        }
        for name in table.columns
        if name.startswith("passes_")
    ]
    rows.append(
        {
            "filter": "all together",
            "intervals removed": int((~table["eligible"]).sum()),
            "share removed": float((~table["eligible"]).mean()),
        }
    )
    return pandas.DataFrame(rows).set_index("filter")


def floor_at_measured(
    raw: pandas.DataFrame, intervals: pandas.DataFrame
) -> pandas.DataFrame:
    """
    The raw estimate raised to the measured active power wherever the
    interval is valid and P is higher (as the Stage 1 estimate is floored).
    """
    measured = intervals.loc[
        intervals["all_circuits_present"], ["site_id", "t_aest", "active_power"]
    ]
    merged = raw[["site_id", "t_aest", "available_power_estimate"]].merge(
        measured, on=["site_id", "t_aest"], how="left"
    )
    floored = numpy.fmax(
        merged["available_power_estimate"].to_numpy(),
        merged["active_power"].to_numpy(dtype=float),
    )
    return merged[["site_id", "t_aest"]].assign(available_power_estimate=floored)


def register(
    month: str, frame: pandas.DataFrame, name: str, replace_sites=None
) -> None:
    """
    Save an estimate (site_id, t_aest, available_power_estimate) as source
    `name`. If the source already exists for the month, its rows for
    `replace_sites` (default: the sites in `frame`) are replaced and the
    other sites are kept, so pilots on different site lists add up.
    """
    from vv_vw_joint.lib import _paths

    folder = _paths.output_directory("cache", create=True)
    staging = folder / f"staging_{name}_{month}.parquet"
    frame = frame[estimate.ESTIMATE_COLUMNS]
    if estimate.is_cached(month, name):
        replaced = (
            set(frame["site_id"]) if replace_sites is None else set(replace_sites)
        )
        kept = pandas.read_parquet(estimate.cache_path(month, name))
        kept = kept.loc[~kept["site_id"].isin(replaced), estimate.ESTIMATE_COLUMNS]
        frame = pandas.concat([kept, frame], ignore_index=True).sort_values(
            ["site_id", "t_aest"]
        )
    frame.to_parquet(staging, index=False)
    estimate.register_estimate_file(month, staging, name)
    staging.unlink()


def build_month(
    month: str,
    fits: pandas.DataFrame,
    grid: pandas.DataFrame,
    joint_settings,
    method: str = "repeat",
    albedo: float = orientation.PAPER.albedo,
    filters: EstimateFilters = HEADLINE,
    source: str = SOURCE,
    detail: pandas.DataFrame | None = None,
    intervals: pandas.DataFrame | None = None,
) -> dict:
    """
    Build the month's estimate, apply the filters, and register two sources:
    `<source>_raw` (eligible intervals, as modelled) and `<source>` (the same,
    floored at measured P). Rows of other sites already registered under
    those names (another pilot) are kept. `detail` and `intervals` from an earlier call can
    be passed in to build another filter variant without recomputing them.
    Returns the detail, the site-interval table, the site gate, the per-interval
    eligibility, the filter summary and the two registered frames.
    """
    from vv_vw_joint.lib import data

    if detail is None:
        detail = month_estimate(month, fits, grid, method, albedo)
    if intervals is None:
        site_ids = sorted(detail["site_id"].unique().tolist())
        intervals = data.local_site_intervals(month, joint_settings, site_ids=site_ids)
    gate = site_quality_gate(detail, intervals, filters, fits)
    eligibility = eligible_intervals(detail, intervals, gate, filters)
    raw = eligibility.loc[eligibility["eligible"], estimate.ESTIMATE_COLUMNS]
    raw = raw.reset_index(drop=True)
    floored = floor_at_measured(raw, intervals)
    # every site of this build is replaced (also those the filters removed)
    built_sites = set(detail["site_id"]) | set(fits["site_id"])
    register(month, raw, f"{source}_raw", replace_sites=built_sites)
    register(month, floored, source, replace_sites=built_sites)
    return {
        "detail": detail,
        "intervals": intervals,
        "gate": gate,
        "eligibility": eligibility,
        "filter_summary": filter_summary(eligibility),
        "raw": raw,
        "floored": floored,
        "filters": filters,
    }


# ---------------------------------------------------------------------------
# 4. Accuracy where nothing limits the output
# ---------------------------------------------------------------------------
def unconstrained(intervals: pandas.DataFrame) -> pandas.Series:
    """Intervals where nothing should hold P below the available power (see the constants)."""
    return (
        intervals["all_circuits_present"].eq(True)
        & (intervals["voltage"] < UNCONSTRAINED_MAXIMUM_VOLTAGE)
        & (intervals["active_power"] > 0)
        & (
            intervals["active_power"]
            < UNCONSTRAINED_MAXIMUM_RATING_SHARE * intervals["rating"]
        )
    )


def accuracy_table(
    intervals: pandas.DataFrame,
    estimates: dict,
    common_intervals_only: bool = True,
) -> pandas.DataFrame:
    """
    For each named estimate (site_id, t_aest, available_power_estimate), on
    the unconstrained intervals: coverage, estimated / measured energy, and
    the error (estimate - measured) as a share of the rating (median, P10,
    P90, mean absolute). With common_intervals_only, every estimate is judged
    on the intervals where all of them exist, so the rows compare like with
    like.
    """
    base = intervals.loc[
        unconstrained(intervals), ["site_id", "t_aest", "active_power", "rating"]
    ]
    joined = base.copy()
    for name, frame in estimates.items():
        joined = joined.merge(
            frame.rename(columns={"available_power_estimate": name})[
                ["site_id", "t_aest", name]
            ],
            on=["site_id", "t_aest"],
            how="left",
        )
    judged = joined.dropna(subset=list(estimates))
    rows = []
    for name in estimates:
        frame = judged if common_intervals_only else joined.dropna(subset=[name])
        error = (frame[name] - frame["active_power"]) / frame["rating"]
        rows.append(
            {
                "estimate": name,
                "unconstrained intervals": len(base),
                "with this estimate": int(joined[name].notna().sum()),
                "coverage": joined[name].notna().mean(),
                "intervals judged": len(frame),
                "estimated / measured energy": frame[name].sum()
                / frame["active_power"].sum(),
                "error, median (% of rating)": 100 * error.median(),
                "error, P10 (% of rating)": 100 * error.quantile(0.1),
                "error, P90 (% of rating)": 100 * error.quantile(0.9),
                "error, mean absolute (% of rating)": 100 * error.abs().mean(),
                "estimate below measured (share)": (error < -1e-9).mean(),
            }
        )
    return pandas.DataFrame(rows).set_index("estimate")
