"""
Panel orientation (tilt, azimuth) and effective capacity per site, from 5-minute
AC power: the pvlib pilot, step 1 (notebook 05).
==============================================================================

Method: Huang et al., Solar Energy 321 (2027) 115313, "clear-sky + Huber loss",
as written in its Sections 2.2-2.4 (checked on the paper 21 Dec 2026):

- modelled irradiance: pvlib Ineichen clear-sky GHI, DNI, DHI at the site,
  at 5-minute resolution, transposed with the Perez-Driesse model;
- modelled power  P_hat = G_POA(tilt, azimuth) / 1000 W/m2 x C_eff  (Eq. 4;
  no temperature or clipping term: the paper tested both and kept Eq. 4);
- objective: mean Huber loss of the relative residual r = (P - P_hat) / P_hat,
  delta = 0.1 (Eqs. 6-7);
- search: SciPy differential evolution, tilt 0-30 deg and azimuth 0-360 deg
  as whole degrees, C_eff 60-100% of the DC capacity; population 15 per
  parameter, at most 50 generations, tolerance 0.01, seed 42, polished;
- hours used (Section 2.3): hourly GHI >= 250 W/m2, solar zenith <= 75 deg,
  direct fraction F = direct horizontal / global >= 0.6 (Section 3.1);
  days with >= 4 such hours, >= 2 before and >= 2 after solar noon; a site
  needs >= 100 observations.

Changes from the paper, all made because the data differ:
- F and the hourly GHI come from the BoM satellite product (10-minute, DNI x
  sin(elevation) / GHI, averaged over the hour) instead of ERA5 (hourly);
- power is the site's measured AC power (summed PV circuits), not DC per MPPT
  string; one orientation is fitted per site (conformance is assessed per site);
- extra filters of ours (so neither Volt-Watt nor a fault shapes the fit):
  valid intervals only, site voltage below 253 V (the Volt-Watt curve starts
  there, so it cannot hold output down below it), P > 0; an hour counts only
  if it holds at least 6 of its 12 five-minute readings and 4 of its 6 BoM
  readings. Optional (off, as the paper's baseline): drop readings at or above
  95% of the AC rating (clipping).

Checks of ours on each fit (thresholds labelled; not from the paper): the
PVAnalytics `infer_orientation_fit_pvwatts` cross-check, the fit repeated per
season in each year, compared with the same season in the other year
(stability), and flags (see FLAG_DESCRIPTIONS).

Azimuth: degrees clockwise from north (pvlib and the paper).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy
import pandas

from vv_vw_joint.lib import _paths  # noqa: F401  (repository paths)

#: Project time base: AEST, UTC+10, no daylight saving (pvlib's sign convention).
AEST_TIMEZONE = "Etc/GMT-10"


@dataclass(frozen=True)
class FitSettings:
    """Every choice behind an orientation fit. Paper values unless marked (ours)."""

    direct_fraction_threshold: float = 0.6
    minimum_hourly_ghi: float = 250.0
    maximum_solar_zenith: float = 75.0
    minimum_hours_per_day: int = 4
    minimum_hours_each_side_of_noon: int = 2
    minimum_observations: int = 100
    huber_delta: float = 0.1
    tilt_bounds: tuple[float, float] = (0.0, 30.0)
    azimuth_bounds: tuple[float, float] = (0.0, 360.0)
    capacity_share_bounds: tuple[float, float] = (0.6, 1.0)
    population_size: int = 15
    maximum_generations: int = 50
    tolerance: float = 0.01
    seed: int = 42
    polish: bool = True
    # (ours) data filters
    maximum_voltage: float = 253.0  # was 250 V until 21 Dec 2026
    minimum_observations_per_hour: int = 6
    minimum_bom_readings_per_hour: int = 4
    drop_at_or_above_rating_share: float | None = None
    quality_masks: tuple[int, ...] | None = None
    # (ours) pvlib defaults the paper does not state
    albedo: float = 0.25
    # (ours) shift applied to the 5-minute timestamps before the sun position
    # is computed (minutes); 0 = the timestamp is taken as the reading's instant
    time_offset_minutes: float = 0.0

    def with_changes(self, **changes) -> FitSettings:
        return replace(self, **changes)

    def describe(self) -> dict:
        return asdict(self)


PAPER = FitSettings()

#: (ours) thresholds for the flags.
LOW_TILT_DEGREES = 5.0  # paper finding: azimuth not recoverable below 5 deg
WEAK_FIT_R_SQUARED = 0.3
CROSS_CHECK_TILT_DEGREES = 10.0
CROSS_CHECK_AZIMUTH_DEGREES = 45.0
#: The stability flag is not raised for now (decided 21 Dec 2026): the
#: same-season comparison across years is kept as information (columns
#: same_season_*), but it mostly measures fit noise (a few weeks of clear hours
#: per season and year), not system changes. Options recorded in the project
#: note pvlib_pilot_design_2026-12-21 (year against year; capacity fitted per
#: month with the orientation fixed; split halves; drop).
STABILITY_FLAG_ENABLED = False
STABILITY_TILT_DEGREES = 10.0
STABILITY_AZIMUTH_DEGREES = 45.0
STABILITY_CAPACITY_SHARE = 0.15

FLAG_DESCRIPTIONS = {
    "no_dc_capacity": "no DC capacity in the metadata: not fitted",
    "too_few_observations": "fewer observations than the minimum after filtering: not fitted",
    "low_tilt_azimuth_unreliable": f"fitted tilt below {LOW_TILT_DEGREES:g} deg: azimuth cannot be recovered (paper, Section 3.3)",
    "capacity_at_bound": "effective capacity at a search bound (60% or 100% of DC)",
    "tilt_at_bound": "fitted tilt at the upper search bound (30 deg in the paper): the true tilt may be higher",
    "weak_fit": f"R2 of the fit below {WEAK_FIT_R_SQUARED:g} (ours)",
    "cross_check_disagrees": f"PVAnalytics differs by > {CROSS_CHECK_TILT_DEGREES:g} deg tilt or > {CROSS_CHECK_AZIMUTH_DEGREES:g} deg azimuth (ours)",
    "unstable_over_time": f"the same season fitted in different years differs by > {STABILITY_TILT_DEGREES:g} deg tilt, > {STABILITY_AZIMUTH_DEGREES:g} deg azimuth (tilt >= {LOW_TILT_DEGREES:g} deg) or > {STABILITY_CAPACITY_SHARE:.0%} capacity share (ours): the system may have changed",
    "grid_points_disagree": "the site's PV circuits map to different BoM grid points",
}


# ---------------------------------------------------------------------------
# 1. Hours: BoM direct fraction, GHI and solar zenith per grid point
# ---------------------------------------------------------------------------
def _aest_index(times) -> pandas.DatetimeIndex:
    return pandas.DatetimeIndex(pandas.to_datetime(times)).tz_localize(AEST_TIMEZONE)


def hourly_irradiance(
    bom: pandas.DataFrame, settings: FitSettings = PAPER
) -> pandas.DataFrame:
    """
    One row per BoM grid point and AEST hour: hourly means of GHI and direct
    horizontal irradiance, the direct fraction F, the solar zenith and hour
    angle at the middle of the hour (pvlib, at the grid point), and whether
    the hour passes the paper's hour-level filters (`hour_selected`).
    """
    import pvlib

    frame = bom
    if settings.quality_masks is not None:
        frame = frame.loc[frame["quality_mask"].isin(settings.quality_masks)]
    frame = frame.assign(hour=pandas.to_datetime(frame["t_aest"]).dt.floor("h"))
    hours = (
        frame.groupby(["latitude", "longitude", "hour"])
        .agg(
            hourly_ghi=("surface_global_irradiance", "mean"),
            hourly_direct_horizontal=("direct_horizontal_irradiance", "mean"),
            bom_readings=("surface_global_irradiance", "count"),
        )
        .reset_index()
    )
    hours["direct_fraction"] = hours["hourly_direct_horizontal"] / hours[
        "hourly_ghi"
    ].where(hours["hourly_ghi"] > 0)
    parts = []
    for (latitude, longitude), group in hours.groupby(["latitude", "longitude"]):
        middle = _aest_index(group["hour"] + pandas.Timedelta(minutes=30))
        position = pvlib.solarposition.get_solarposition(middle, latitude, longitude)
        equation_of_time = pvlib.solarposition.equation_of_time_spencer71(
            middle.dayofyear
        )
        group = group.assign(
            solar_zenith=position["apparent_zenith"].to_numpy(),
            hour_angle=numpy.asarray(
                pvlib.solarposition.hour_angle(middle, longitude, equation_of_time)
            ),
        )
        parts.append(group)
    hours = pandas.concat(parts, ignore_index=True) if parts else hours
    hours["before_solar_noon"] = hours["hour_angle"] < 0
    hours["hour_selected"] = (
        (hours["bom_readings"] >= settings.minimum_bom_readings_per_hour)
        & (hours["hourly_ghi"] >= settings.minimum_hourly_ghi)
        & (hours["solar_zenith"] <= settings.maximum_solar_zenith)
        & (hours["direct_fraction"] >= settings.direct_fraction_threshold)
    )
    return hours


# ---------------------------------------------------------------------------
# 2. Observations: the site's readings in the selected hours and days
# ---------------------------------------------------------------------------
def site_observations(
    intervals: pandas.DataFrame,
    hours: pandas.DataFrame,
    settings: FitSettings = PAPER,
) -> pandas.DataFrame:
    """
    The 5-minute readings of ONE site (site-interval table rows) that enter its
    fit: valid, voltage below the limit, P > 0, in a selected hour of its grid
    point (`hours` already limited to that point), in a day that keeps
    enough hours on both sides of solar noon. Columns: site_id, t_aest, hour,
    day, active_power, rating.
    """
    readings = intervals.loc[
        intervals["all_circuits_present"]
        & (intervals["voltage"] < settings.maximum_voltage)
        & (intervals["active_power"] > 0),
        ["site_id", "t_aest", "day", "active_power", "rating"],
    ]
    if settings.drop_at_or_above_rating_share is not None:
        readings = readings.loc[
            readings["active_power"]
            < settings.drop_at_or_above_rating_share * readings["rating"]
        ]
    offset = pandas.Timedelta(minutes=settings.time_offset_minutes)
    readings = readings.assign(
        hour=(pandas.to_datetime(readings["t_aest"]) + offset).dt.floor("h")
    )
    selected = hours.loc[hours["hour_selected"], ["hour", "before_solar_noon"]]
    readings = readings.merge(selected, on="hour", how="inner")
    per_hour = readings.groupby("hour")["active_power"].transform("size")
    readings = readings.loc[per_hour >= settings.minimum_observations_per_hour]
    day_hours = (
        readings.drop_duplicates("hour")
        .groupby("day")
        .agg(
            hours=("hour", "size"),
            before=("before_solar_noon", "sum"),
        )
    )
    day_hours["after"] = day_hours["hours"] - day_hours["before"]
    kept_days = day_hours.index[
        (day_hours["hours"] >= settings.minimum_hours_per_day)
        & (day_hours["before"] >= settings.minimum_hours_each_side_of_noon)
        & (day_hours["after"] >= settings.minimum_hours_each_side_of_noon)
    ]
    readings = readings.loc[readings["day"].isin(kept_days)]
    return readings.drop(columns="before_solar_noon").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Clear-sky irradiance and a fast Perez-Driesse transposition
# ---------------------------------------------------------------------------
def clear_sky_inputs(
    times, latitude: float, longitude: float, settings: FitSettings = PAPER
) -> pandas.DataFrame:
    """
    pvlib Ineichen clear-sky GHI, DNI and DHI at the site for the given AEST
    timestamps (plus settings.time_offset_minutes), the sun position, and the
    Perez-Driesse sky coefficients F1 and F2. F1 and F2 do not depend on the
    panel orientation, so they are taken once here (from pvlib's own
    perez_driesse components at two reference surfaces) and the transposition
    for each candidate orientation is a few array operations
    (plane_of_array); test_orientation checks it against pvlib.
    """
    import pvlib

    instants = _aest_index(
        pandas.to_datetime(times)
        + pandas.Timedelta(minutes=settings.time_offset_minutes)
    )
    altitude = pvlib.location.lookup_altitude(latitude, longitude)
    location = pvlib.location.Location(
        latitude, longitude, tz=AEST_TIMEZONE, altitude=altitude
    )
    position = location.get_solarposition(instants)
    clear = location.get_clearsky(instants, model="ineichen", solar_position=position)
    return transposition_inputs(
        instants, clear["ghi"], clear["dni"], clear["dhi"], position
    )


def transposition_inputs(instants, ghi, dni, dhi, position) -> pandas.DataFrame:
    """
    Inputs for plane_of_array from any horizontal irradiance (clear-sky for the
    fit, BoM for the estimate): GHI, DNI, DHI, the sun position (pvlib
    apparent zenith and azimuth) and the Perez-Driesse sky coefficients F1 and
    F2, taken from pvlib's own perez_driesse components at two reference
    surfaces (they do not depend on the panel orientation).
    """
    import pvlib

    ghi = pandas.Series(numpy.asarray(ghi, dtype=float), index=instants)
    dni = pandas.Series(numpy.asarray(dni, dtype=float), index=instants)
    dhi = pandas.Series(numpy.asarray(dhi, dtype=float), index=instants)
    zenith = pandas.Series(
        numpy.asarray(position["apparent_zenith"], dtype=float), index=instants
    )
    azimuth = pandas.Series(
        numpy.asarray(position["azimuth"], dtype=float), index=instants
    )
    dni_extra = pvlib.irradiance.get_extra_radiation(instants)
    horizontal = pvlib.irradiance.perez_driesse(
        0.0, 180.0, dhi, dni, dni_extra, zenith, azimuth, return_components=True
    )
    vertical = pvlib.irradiance.perez_driesse(
        90.0, 180.0, dhi, dni, dni_extra, zenith, azimuth, return_components=True
    )
    diffuse = dhi.where(dhi > 0)
    first = (1.0 - horizontal["poa_isotropic"] / diffuse).fillna(0.0)
    second = (vertical["poa_horizon"] / diffuse).fillna(0.0)
    return pandas.DataFrame(
        {
            "ghi": ghi.to_numpy(),
            "dni": dni.to_numpy(),
            "dhi": dhi.to_numpy(),
            "solar_zenith": zenith.to_numpy(),
            "solar_azimuth": azimuth.to_numpy(),
            "perez_f1": first.to_numpy(),
            "perez_f2": second.to_numpy(),
        }
    )


def plane_of_array(
    inputs: pandas.DataFrame, tilt: float, azimuth: float, albedo: float = 0.25
) -> numpy.ndarray:
    """
    Plane-of-array irradiance (W/m2) for one orientation: beam + Perez-Driesse
    sky diffuse + ground-reflected, the same sum as
    pvlib.irradiance.get_total_irradiance(model='perez-driesse').
    """
    tilt_radians = numpy.radians(tilt)
    zenith = numpy.radians(inputs["solar_zenith"].to_numpy())
    cos_incidence = numpy.cos(tilt_radians) * numpy.cos(zenith) + numpy.sin(
        tilt_radians
    ) * numpy.sin(zenith) * numpy.cos(
        numpy.radians(inputs["solar_azimuth"].to_numpy() - azimuth)
    )
    cos_incidence = numpy.clip(cos_incidence, -1.0, 1.0)
    facing = numpy.maximum(cos_incidence, 0.0)
    beam = inputs["dni"].to_numpy() * facing
    cos_zenith = numpy.maximum(numpy.cos(zenith), numpy.cos(numpy.radians(85.0)))
    first = inputs["perez_f1"].to_numpy()
    sky = inputs["dhi"].to_numpy() * (
        0.5 * (1.0 - first) * (1.0 + numpy.cos(tilt_radians))
        + first * facing / cos_zenith
        + inputs["perez_f2"].to_numpy() * numpy.sin(tilt_radians)
    )
    sky = numpy.maximum(sky, 0.0)
    ground = inputs["ghi"].to_numpy() * albedo * (1.0 - numpy.cos(tilt_radians)) * 0.5
    return beam + sky + ground


# ---------------------------------------------------------------------------
# 4. The fit
# ---------------------------------------------------------------------------
def huber_loss(measured, modelled, delta: float) -> float:
    """Mean Huber loss of the relative residual (P - P_hat) / P_hat (paper Eqs. 6-7)."""
    modelled = numpy.asarray(modelled, dtype=float)
    residual = (numpy.asarray(measured, dtype=float) - modelled) / numpy.where(
        modelled > 0, modelled, numpy.nan
    )
    residual = numpy.where(numpy.isnan(residual), 1e3, residual)
    size = numpy.abs(residual)
    loss = numpy.where(size <= delta, 0.5 * residual**2, delta * (size - 0.5 * delta))
    return float(loss.mean())


def r_squared(measured, modelled) -> float:
    measured = numpy.asarray(measured, dtype=float)
    total = ((measured - measured.mean()) ** 2).sum()
    if total <= 0:
        return float("nan")
    return float(1.0 - ((measured - numpy.asarray(modelled)) ** 2).sum() / total)


class _Objective:
    """Picklable objective for differential evolution (parameters: tilt, azimuth, C_eff)."""

    def __init__(self, inputs, power, delta, albedo):
        self.inputs = inputs
        self.power = power
        self.delta = delta
        self.albedo = albedo

    def __call__(self, parameters) -> float:
        tilt, azimuth, capacity = parameters
        modelled = plane_of_array(self.inputs, tilt, azimuth, self.albedo) / 1000.0
        return huber_loss(self.power, modelled * capacity, self.delta)


def fit_orientation(
    power,
    inputs: pandas.DataFrame,
    dc_capacity_kw: float,
    settings: FitSettings = PAPER,
) -> dict:
    """
    Tilt, azimuth and effective capacity minimising the mean Huber loss
    (paper Section 2.4), for measured power (kW) and clear_sky_inputs at the
    same instants.
    """
    from scipy.optimize import differential_evolution

    power = numpy.asarray(power, dtype=float)
    low, high = settings.capacity_share_bounds
    objective = _Objective(inputs, power, settings.huber_delta, settings.albedo)
    result = differential_evolution(
        objective,
        bounds=[
            settings.tilt_bounds,
            settings.azimuth_bounds,
            (low * dc_capacity_kw, high * dc_capacity_kw),
        ],
        integrality=[True, True, False],
        popsize=settings.population_size,
        maxiter=settings.maximum_generations,
        tol=settings.tolerance,
        seed=settings.seed,
        polish=settings.polish,
    )
    tilt, azimuth, capacity = result.x
    tilt, azimuth = float(round(tilt)), float(round(azimuth)) % 360.0
    modelled = (
        plane_of_array(inputs, tilt, azimuth, settings.albedo) / 1000.0 * capacity
    )
    return {
        "tilt": tilt,
        "azimuth": azimuth,
        "effective_capacity_kw": float(capacity),
        "capacity_share_of_dc": float(capacity / dc_capacity_kw),
        "huber_loss": float(result.fun),
        "r_squared": r_squared(power, modelled),
        "observations": int(len(power)),
        "optimiser_converged": bool(result.success),
    }


def circular_difference(first, second) -> numpy.ndarray:
    """Smallest absolute difference between two azimuths (deg), paper Eq. 8."""
    difference = numpy.abs(numpy.asarray(first) - numpy.asarray(second)) % 360.0
    return numpy.minimum(difference, 360.0 - difference)


def circular_spread(azimuths) -> float:
    """Largest circular difference from the circular mean (deg)."""
    angles = numpy.radians(numpy.asarray(azimuths, dtype=float))
    if len(angles) == 0:
        return float("nan")
    mean = numpy.degrees(
        numpy.arctan2(numpy.sin(angles).mean(), numpy.cos(angles).mean())
    )
    return float(circular_difference(numpy.degrees(angles), mean).max())


def pvanalytics_cross_check(
    power, inputs: pandas.DataFrame, times, settings: FitSettings = PAPER
) -> dict:
    """
    PVAnalytics `infer_orientation_fit_pvwatts` on the same observations and
    clear-sky irradiance, with its own defaults (tilt 0-90 deg: it starts its
    search at 45 deg, so the paper's 0-30 deg range cannot be passed; a
    PVWatts model with temperature and a DC limit, fitted by least squares).
    An independent second opinion, not the same method. NaN if it fails.
    """
    try:
        from pvanalytics.system import infer_orientation_fit_pvwatts

        index = _aest_index(times)
        series = {
            name: pandas.Series(inputs[column].to_numpy(), index=index)
            for name, column in (
                ("ghi", "ghi"),
                ("dhi", "dhi"),
                ("dni", "dni"),
                ("solar_zenith", "solar_zenith"),
                ("solar_azimuth", "solar_azimuth"),
            )
        }
        tilt, azimuth, fit_r_squared = infer_orientation_fit_pvwatts(
            pandas.Series(numpy.asarray(power, dtype=float), index=index),
            **series,
        )
        return {
            "pvanalytics_tilt": float(tilt),
            "pvanalytics_azimuth": float(azimuth) % 360.0,
            "pvanalytics_r_squared": float(fit_r_squared),
        }
    except Exception as error:  # the cross-check must never stop the fit
        return {
            "pvanalytics_tilt": numpy.nan,
            "pvanalytics_azimuth": numpy.nan,
            "pvanalytics_r_squared": numpy.nan,
            "pvanalytics_error": str(error)[:200],
        }


#: Southern-hemisphere seasons; December belongs to the summer of the next
#: calendar year (Dec 2024 - Feb 2025 is summer 2025).
SEASONS = {
    12: "summer",
    1: "summer",
    2: "summer",
    3: "autumn",
    4: "autumn",
    5: "autumn",
    6: "winter",
    7: "winter",
    8: "winter",
    9: "spring",
    10: "spring",
    11: "spring",
}


def season_labels(times) -> pandas.DataFrame:
    """Season and season year of each timestamp (December counts with the next year)."""
    stamps = pandas.to_datetime(pandas.Series(times)).reset_index(drop=True)
    month = stamps.dt.month
    return pandas.DataFrame(
        {
            "season": month.map(SEASONS),
            "season_year": stamps.dt.year + (month == 12).astype(int),
        }
    )


def stability_by_season(
    observations: pandas.DataFrame,
    inputs: pandas.DataFrame,
    dc_capacity_kw: float,
    settings: FitSettings = PAPER,
) -> pandas.DataFrame:
    """
    The fit repeated for each season of each year with enough observations
    (season, season_year, and the fit's columns). The same season in two
    years should give the same orientation and capacity; different seasons
    need not (the model has no temperature or incidence-angle term, so the
    fitted values move with the season).
    """
    labels = season_labels(observations["t_aest"])
    rows = []
    for (season, year), group in labels.groupby(["season", "season_year"]):
        mask = numpy.zeros(len(labels), dtype=bool)
        mask[group.index.to_numpy()] = True
        if mask.sum() < settings.minimum_observations:
            continue
        fitted = fit_orientation(
            observations["active_power"].to_numpy()[mask],
            inputs.loc[mask].reset_index(drop=True),
            dc_capacity_kw,
            settings,
        )
        rows.append({"season": season, "season_year": int(year), **fitted})
    return pandas.DataFrame(rows)


def _largest_circular_difference(azimuths) -> float:
    values = numpy.asarray(azimuths, dtype=float)
    if len(values) < 2:
        return 0.0
    return float(
        max(
            circular_difference(first, second)
            for index, first in enumerate(values)
            for second in values[index + 1 :]
        )
    )


def same_season_changes(seasonal: pandas.DataFrame) -> dict:
    """
    The largest change between years within the same season (tilt, azimuth,
    capacity share), over the seasons fitted in at least two years; and, for
    information, the spread of tilt across all seasonal fits.
    """
    result = {
        "seasonal_fits": int(len(seasonal)),
        "seasons_compared_across_years": 0,
        "same_season_tilt_change": numpy.nan,
        "same_season_azimuth_change": numpy.nan,
        "same_season_capacity_share_change": numpy.nan,
        "tilt_range_across_seasons": numpy.nan,
    }
    if seasonal.empty:
        return result
    result["tilt_range_across_seasons"] = float(
        seasonal["tilt"].max() - seasonal["tilt"].min()
    )
    tilt, azimuth, capacity = [], [], []
    for _, group in seasonal.groupby("season"):
        if len(group) < 2:
            continue
        tilt.append(group["tilt"].max() - group["tilt"].min())
        azimuth.append(_largest_circular_difference(group["azimuth"]))
        capacity.append(
            group["capacity_share_of_dc"].max() - group["capacity_share_of_dc"].min()
        )
    if tilt:
        result.update(
            seasons_compared_across_years=len(tilt),
            same_season_tilt_change=float(max(tilt)),
            same_season_azimuth_change=float(max(azimuth)),
            same_season_capacity_share_change=float(max(capacity)),
        )
    return result


def fit_flags(row: dict, include_stability: bool | None = None) -> list[str]:
    """
    Flags (FLAG_DESCRIPTIONS) for one fitted site row. include_stability
    (default STABILITY_FLAG_ENABLED) adds "unstable_over_time".
    """
    if include_stability is None:
        include_stability = STABILITY_FLAG_ENABLED
    flags = []
    if row.get("grid_points_disagree"):
        flags.append("grid_points_disagree")
    if row.get("fit_status") != "fitted":
        return [row.get("fit_status")] + flags
    if row["tilt"] < LOW_TILT_DEGREES:
        flags.append("low_tilt_azimuth_unreliable")
    if row["tilt"] >= row.get("tilt_bounds", PAPER.tilt_bounds)[1]:
        flags.append("tilt_at_bound")
    low, high = row.get("capacity_share_bounds", PAPER.capacity_share_bounds)
    if (
        row["capacity_share_of_dc"] <= low + 0.01
        or row["capacity_share_of_dc"] >= high - 0.01
    ):
        flags.append("capacity_at_bound")
    if not row["r_squared"] >= WEAK_FIT_R_SQUARED:
        flags.append("weak_fit")
    if numpy.isfinite(row.get("pvanalytics_tilt", numpy.nan)):
        tilt_gap = abs(row["tilt"] - row["pvanalytics_tilt"])
        azimuth_gap = float(
            circular_difference(row["azimuth"], row["pvanalytics_azimuth"])
        )
        if tilt_gap > CROSS_CHECK_TILT_DEGREES or (
            row["tilt"] >= LOW_TILT_DEGREES
            and azimuth_gap > CROSS_CHECK_AZIMUTH_DEGREES
        ):
            flags.append("cross_check_disagrees")
    if (
        include_stability
        and row.get("seasons_compared_across_years", 0) >= 1
        and (
            row["same_season_tilt_change"] > STABILITY_TILT_DEGREES
            or (
                row["tilt"] >= LOW_TILT_DEGREES
                and row["same_season_azimuth_change"] > STABILITY_AZIMUTH_DEGREES
            )
            or row["same_season_capacity_share_change"] > STABILITY_CAPACITY_SHARE
        )
    ):
        flags.append("unstable_over_time")
    return flags


def fit_site(
    site: dict,
    observations: pandas.DataFrame,
    settings: FitSettings = PAPER,
    cross_check: bool = True,
    by_season: bool = True,
) -> tuple[dict, pandas.DataFrame]:
    """
    Fit one site from its observations (site_observations). `site` is a row
    of irradiance.site_grid_points. Returns the site's result row and its
    seasonal fits (empty when by_season=False or not fitted).
    """
    row = {
        "site_id": site["site_id"],
        "dc_capacity_kw": site.get("dc_capacity_kw"),
        "ac_capacity_kw": site.get("ac_capacity_kw"),
        "grid_points_disagree": bool(site.get("grid_points_disagree", False)),
        "observations": int(len(observations)),
        "fit_days": int(observations["day"].nunique()) if len(observations) else 0,
        "capacity_share_bounds": settings.capacity_share_bounds,
        "tilt_bounds": settings.tilt_bounds,
    }
    seasonal = pandas.DataFrame()
    dc_capacity = site.get("dc_capacity_kw")
    if dc_capacity is None or not numpy.isfinite(dc_capacity) or dc_capacity <= 0:
        row["fit_status"] = "no_dc_capacity"
    elif len(observations) < settings.minimum_observations:
        row["fit_status"] = "too_few_observations"
    else:
        row["fit_status"] = "fitted"
        inputs = clear_sky_inputs(
            observations["t_aest"],
            float(site["site_latitude"]),
            float(site["site_longitude"]),
            settings,
        )
        power = observations["active_power"].to_numpy()
        row.update(fit_orientation(power, inputs, float(dc_capacity), settings))
        if cross_check:
            row.update(
                pvanalytics_cross_check(power, inputs, observations["t_aest"], settings)
            )
        if by_season:
            seasonal = stability_by_season(
                observations, inputs, float(dc_capacity), settings
            )
            row.update(same_season_changes(seasonal))
            if len(seasonal):
                seasonal.insert(0, "site_id", site["site_id"])
    flags = fit_flags(row)
    row["flags"] = "; ".join(flags)
    row["fit_quality"] = (
        "not fitted"
        if row["fit_status"] != "fitted"
        else ("fitted, no flags" if not flags else "fitted, with flags")
    )
    row.pop("capacity_share_bounds")
    row.pop("tilt_bounds")
    return row, seasonal


# ---------------------------------------------------------------------------
# 5. Collecting observations month by month (local store + BoM cache)
# ---------------------------------------------------------------------------
def collect_observations(
    months,
    grid: pandas.DataFrame,
    joint_settings,
    settings: FitSettings = PAPER,
) -> pandas.DataFrame:
    """
    Fit observations for every site of `grid` (irradiance.site_grid_points)
    over the AEST months, one month at a time (local store intervals + the
    cached BoM rows), so memory stays bounded. Months without BoM in the cache
    are skipped (reported in attrs['months_without_bom']).
    """
    from vv_vw_joint.lib import data, irradiance

    site_ids = grid["site_id"].tolist()
    points = irradiance.unique_points(grid)
    collected, skipped = [], []
    for month in months:
        start = pandas.Timestamp(f"{month}-01")
        bom = irradiance.read_bom(points, start, start + pandas.offsets.MonthBegin(1))
        if bom.empty:
            skipped.append(month)
            continue
        hours = hourly_irradiance(bom, settings)
        intervals = data.local_site_intervals(month, joint_settings, site_ids=site_ids)
        for site in grid.itertuples(index=False):
            site_hours = hours.loc[
                (hours["latitude"] - site.bom_latitude).abs().lt(1e-6)
                & (hours["longitude"] - site.bom_longitude).abs().lt(1e-6)
            ]
            site_intervals = intervals.loc[intervals["site_id"] == site.site_id]
            if site_hours.empty or site_intervals.empty:
                continue
            collected.append(site_observations(site_intervals, site_hours, settings))
    observations = (
        pandas.concat(collected, ignore_index=True)
        if collected
        else pandas.DataFrame(
            columns=["site_id", "t_aest", "day", "active_power", "rating", "hour"]
        )
    )
    observations.attrs["months_without_bom"] = skipped
    return observations


#: Columns of the site table from fit_sites, always present (NaN where not fitted).
SITE_FIT_COLUMNS = [
    "site_id",
    "fit_quality",
    "fit_status",
    "flags",
    "tilt",
    "azimuth",
    "effective_capacity_kw",
    "capacity_share_of_dc",
    "huber_loss",
    "r_squared",
    "observations",
    "fit_days",
    "optimiser_converged",
    "pvanalytics_tilt",
    "pvanalytics_azimuth",
    "pvanalytics_r_squared",
    "seasonal_fits",
    "seasons_compared_across_years",
    "same_season_tilt_change",
    "same_season_azimuth_change",
    "same_season_capacity_share_change",
    "tilt_range_across_seasons",
    "dc_capacity_kw",
    "ac_capacity_kw",
    "grid_points_disagree",
]


def fit_sites(
    grid: pandas.DataFrame,
    observations: pandas.DataFrame,
    settings: FitSettings = PAPER,
    cross_check: bool = True,
    by_season: bool = True,
) -> dict:
    """Fit every site of `grid`; returns {"sites": one row per site, "seasons": seasonal fits}."""
    if cross_check:
        try:
            import pvanalytics  # noqa: F401
        except ImportError as error:
            raise ImportError(
                "The PVAnalytics cross-check needs the pvanalytics package: "
                "`pip install pvanalytics` in this environment, or pass cross_check=False."
            ) from error
    rows, seasons = [], []
    grouped = dict(tuple(observations.groupby("site_id")))
    empty = observations.iloc[0:0]
    for site in grid.to_dict("records"):
        row, seasonal = fit_site(
            site,
            grouped.get(site["site_id"], empty),
            settings,
            cross_check=cross_check,
            by_season=by_season,
        )
        rows.append(row)
        if len(seasonal):
            seasons.append(seasonal)
    sites = pandas.DataFrame(rows)
    extra = [column for column in sites.columns if column not in SITE_FIT_COLUMNS]
    return {
        "sites": sites.reindex(columns=SITE_FIT_COLUMNS + extra),
        "seasons": (
            pandas.concat(seasons, ignore_index=True) if seasons else pandas.DataFrame()
        ),
    }


def flag_counts(sites: pandas.DataFrame) -> pandas.DataFrame:
    """How many sites carry each flag, with its description."""
    counts = {
        flag: int(sites["flags"].str.contains(flag, regex=False).sum())
        for flag in FLAG_DESCRIPTIONS
        if flag != "unstable_over_time" or STABILITY_FLAG_ENABLED
    }
    return pandas.DataFrame(
        {
            "flag": list(counts),
            "sites": list(counts.values()),
            "description": [FLAG_DESCRIPTIONS[flag] for flag in counts],
        }
    )


# ---------------------------------------------------------------------------
# 6. Pilot sites and where the results go (outside the repository)
# ---------------------------------------------------------------------------
def pilot_site_ids(
    month: str,
    joint_settings,
    random_sites: int = 200,
    seed: int = 42,
    include_example_sites: bool = True,
) -> list[int]:
    """
    The pilot's sites: a reproducible random draw of the month's sites (after
    the export-limit exclusion), plus the example sites in
    %LOCALAPPDATA%/ciccada/example_sites.json when they are in the month.
    """
    from standard_plots.lib import sources
    from vv_vw_joint.lib import data

    sites = data.local_site_list(month, joint_settings)
    generator = numpy.random.default_rng(seed)
    count = min(random_sites, len(sites))
    chosen = set(generator.choice(sites.to_numpy(), size=count, replace=False).tolist())
    if include_example_sites:
        listed = sources.example_sites()
        examples = {
            int(entry["site"])
            for entry in listed.values()
            if isinstance(entry, dict) and entry.get("site") is not None
        }
        chosen |= examples & set(sites.tolist())
    return sorted(int(site) for site in chosen)


def observations_path(tag: str):
    """Cached fit observations for one run tag."""
    from vv_vw_joint.lib import _paths

    return _paths.output_directory("cache") / f"orientation_observations_{tag}.parquet"


def results_paths(tag: str) -> dict:
    """Saved fit tables for one run tag."""
    from vv_vw_joint.lib import _paths

    folder = _paths.output_directory("tables")
    return {
        "sites": folder / f"05_orientation_{tag}_sites.parquet",
        "seasons": folder / f"05_orientation_{tag}_seasons.parquet",
    }


def fit_summary(sites: pandas.DataFrame) -> pandas.DataFrame:
    """Fleet-level description of the fits (no site IDs): counts and distributions."""
    fitted = sites.loc[sites["fit_status"] == "fitted"]
    rows = [
        ("sites", len(sites)),
        ("fitted", len(fitted)),
        ("fitted, no flags", int((sites["fit_quality"] == "fitted, no flags").sum())),
        (
            "not fitted: too few observations",
            int((sites["fit_status"] == "too_few_observations").sum()),
        ),
        (
            "not fitted: no DC capacity",
            int((sites["fit_status"] == "no_dc_capacity").sum()),
        ),
    ]
    for column, label in (
        ("tilt", "tilt (deg)"),
        ("capacity_share_of_dc", "effective capacity / DC capacity"),
        ("r_squared", "R2 of the fit"),
        ("observations", "observations per fitted site"),
        ("fit_days", "days per fitted site"),
    ):
        if column in fitted and len(fitted):
            values = fitted[column]
            rows.append(
                (
                    f"{label}: median [P10, P90]",
                    f"{values.median():.3g} [{values.quantile(0.1):.3g}, {values.quantile(0.9):.3g}]",
                )
            )
    if "azimuth" in fitted and len(fitted):
        reliable = fitted.loc[fitted["tilt"] >= LOW_TILT_DEGREES, "azimuth"]
        sectors = pandas.cut(
            (reliable + 22.5) % 360,
            bins=numpy.arange(0, 361, 45),
            labels=["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
            right=False,
        )
        counts = sectors.value_counts().reindex(
            ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        )
        rows.append(
            (
                f"azimuth sector (tilt >= {LOW_TILT_DEGREES:g} deg), sites",
                ", ".join(f"{name} {int(count)}" for name, count in counts.items()),
            )
        )
    return pandas.DataFrame(rows, columns=["measure", "value"]).set_index("measure")


def volt_watt_exposed_site_ids(
    month: str,
    joint_settings,
    minimum_exposed_intervals: int = 10,
    estimate_source: str | None = "stage1_ghi",
) -> list[int]:
    """
    Sites with at least `minimum_exposed_intervals` Volt-Watt-exposed
    intervals (valid, above the ceiling's start) in a whole-month run of
    notebook 02 / 04 (read from its saved site results; the exposure count
    does not depend on the estimate). For a pilot where Volt-Watt matters.
    """
    from vv_vw_joint.lib import pipeline

    results = pipeline.read_month(
        month, joint_settings, None, estimate_source=estimate_source
    )["site_results"]
    chosen = results.loc[
        results["n_volt_watt_exposed"] >= minimum_exposed_intervals, "site_id"
    ]
    return sorted(int(site) for site in chosen)
