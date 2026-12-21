"""
Figures for the joint Volt-VAr / Volt-Watt analysis.

Colours come from standard_plots/lib/palette.py (one colour, one meaning across
the project). Figures are returned, never saved here; notebooks save them to
_paths.output_directory("figures") when needed (outside the repository).
"""

from __future__ import annotations

import matplotlib.pyplot as pyplot
import numpy
import pandas
from shared.ciccada_config import AS4777

from standard_plots.lib import palette
from vv_vw_joint.lib import _paths  # noqa: F401  (puts the repository root on sys.path)
from vv_vw_joint.lib.joint_requirement import crossover_voltage

# Set-points of the two curves (Australia A, Tables 3.6 and 3.7).
_VOLT_VAR = AS4777["VVAR"]
_VOLT_WATT = AS4777["VW"]


def _shade_binding_limit(axis, limits: pandas.DataFrame, with_labels: bool) -> None:
    """Shade where the circle (Volt-VAr) or the Volt-Watt cap sets P (Volt-Watt also hatched)."""
    voltage = limits["voltage"]
    lowest, highest = axis.get_ylim()
    for label, colour, hatch, name in (
        (
            "circle",
            palette.MECHANISM["voltvar"],
            None,
            "Power circle limit sets P (Volt-VAr)",
        ),
        ("volt_watt", palette.MECHANISM["voltwatt"], "//", "Volt-Watt cap sets P"),
    ):
        mask = (limits["binding_limit"] == label).to_numpy()
        axis.fill_between(
            voltage,
            lowest,
            highest,
            where=mask,
            facecolor=colour,
            alpha=palette.BAND_ALPHA,
            edgecolor=colour,
            hatch=hatch,
            linewidth=0,
            label=name if with_labels else None,
        )
    axis.set_ylim(lowest, highest)


def _set_point_markers(axes, crossover: float) -> None:
    """
    Vertical markers on every panel, labelled on the top one:
      Volt-VAr starts at V3 (240 V) and reaches full absorption at V4 (258 V);
      Volt-Watt starts at V1 (253 V) and reaches its 20% floor at V2 (260 V);
      the crossover where the Volt-Watt cap drops below the circle.
    """
    markers = (
        (
            _VOLT_VAR["V3"],
            palette.MECHANISM["voltvar"],
            "--",
            f"Volt-VAr starts\n{_VOLT_VAR['V3']:.0f} V",
        ),
        (
            _VOLT_VAR["V4"],
            palette.MECHANISM["voltvar"],
            "--",
            f"Volt-VAr full\n{_VOLT_VAR['V4']:.0f} V",
        ),
        (
            _VOLT_WATT["V1"],
            palette.MECHANISM["voltwatt"],
            "-.",
            f"Volt-Watt starts\n{_VOLT_WATT['V1']:.0f} V",
        ),
        (
            _VOLT_WATT["V2"],
            palette.MECHANISM["voltwatt"],
            "-.",
            f"Volt-Watt floor\n{_VOLT_WATT['V2']:.0f} V",
        ),
    )
    for axis in axes:
        for voltage, colour, style, _ in markers:
            axis.axvline(voltage, color=colour, linestyle=style, linewidth=1, alpha=0.8)
        axis.axvline(
            crossover, color=palette.REFERENCE["threshold"], linestyle=":", linewidth=1
        )
    top_axis, bottom_axis = axes[0], axes[-1]
    for voltage, colour, _, text in markers:
        top_axis.annotate(
            text,
            xy=(voltage, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=colour,
        )
    # The crossover is 1 V from the Volt-Watt start: label it inside the bottom panel.
    bottom_axis.annotate(
        f"crossover {crossover:.1f} V",
        xy=(crossover, 0.04),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8,
        color=palette.REFERENCE["text"],
    )


def plot_active_power_limits(limits: pandas.DataFrame, title: str | None = None):
    """
    Two panels against voltage (from reference_cases.limits_against_voltage):

    Reactive power: the Volt-VAr curve (Table 3.7) and the accepted band at the
        expected P. Where Volt-Watt lowers P below 60%, Figure 2.1 lowers the
        minimum to 44%, so the band opens up above the crossover.
    Active power: the rating circle with the curve Q (Volt-VAr), the Volt-Watt
        cap (Table 3.6), the available power, and the expected P (the lowest).

    Shading (active-power panel) marks which limit sets P. Markers: where each mode starts and
    reaches its end point, and the crossover. Returns the matplotlib figure.
    """
    figure, (reactive_axis, active_axis) = pyplot.subplots(
        2, 1, figsize=(9, 7.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]}
    )
    voltage = limits["voltage"]
    volt_var_colour = palette.MECHANISM["voltvar"]
    volt_watt_colour = palette.MECHANISM["voltwatt"]

    # Reactive power (generator convention: absorbing is negative).
    reactive_axis.fill_between(
        voltage,
        limits["accepted_reactive_power_lower_percent"],
        limits["accepted_reactive_power_upper_percent"],
        color=palette.REFERENCE["band"],
        alpha=0.25,
        linewidth=0,
        label="Accepted at the expected P (Figure 2.1 minimum, no tolerance)",
    )
    reactive_axis.plot(
        voltage,
        limits["accepted_reactive_power_upper_percent"],
        color=palette.REFERENCE["required"],
        linestyle=":",
        linewidth=1.2,
        label="Least absorption accepted",
    )
    reactive_axis.plot(
        voltage,
        limits["volt_var_curve_percent"],
        color=palette.QUANTITY["Q"],
        linewidth=2.5,
        label="Volt-VAr curve (Table 3.7)",
    )
    reactive_axis.axhline(0, color=palette.REFERENCE["zero"], linewidth=0.6)
    reactive_axis.set_ylim(-70, 10)
    reactive_axis.set_ylabel("Reactive power (% of rating)\n+ supply / − absorb")

    # Active power.
    active_axis.set_ylim(0, 105)
    available_percent = float(limits.attrs.get("available_percent", float("nan")))
    active_axis.plot(
        voltage,
        limits["circle_limit_percent"],
        color=volt_var_colour,
        linestyle="--",
        label="Power circle limit: √(100² − Q_curve²)",
    )
    active_axis.plot(
        voltage,
        limits["volt_watt_cap_percent"],
        color=volt_watt_colour,
        linestyle="-.",
        label="Volt-Watt cap (Table 3.6)",
    )
    if available_percent == available_percent:  # not NaN
        active_axis.axhline(
            available_percent,
            color=palette.QUANTITY["potential"],
            linewidth=1.2,
            label=f"Available power ({available_percent:.0f}%)",
        )
    active_axis.plot(
        voltage,
        limits["expected_active_power_percent"],
        color=palette.QUANTITY["P"],
        linewidth=2.5,
        label="Expected active power = lowest limit",
    )
    active_axis.set_ylabel("Active power (% of rating)")
    active_axis.set_xlabel("Voltage (V)")

    _shade_binding_limit(active_axis, limits, with_labels=True)
    for axis in (reactive_axis, active_axis):
        axis.grid(color=palette.REFERENCE["grid"])
        axis.set_xlim(voltage.min(), voltage.max())
    _set_point_markers((reactive_axis, active_axis), crossover_voltage())

    reactive_axis.legend(loc="lower left", fontsize=8, frameon=False)
    active_axis.legend(loc="lower left", fontsize=8, frameon=False)
    figure.suptitle(
        title
        or "Volt-VAr and Volt-Watt limits against voltage (Australia A, 100% available)",
        y=0.995,
    )
    figure.tight_layout()
    return figure


def plot_operating_surface(
    surface: dict,
    limits: pandas.DataFrame | None = None,
    title: str | None = None,
    elevation: float = 22.0,
    azimuth: float = -60.0,
):
    """
    3-D view (from reference_cases.operating_surface): voltage on x, reactive
    power on y, active power on z. The surface is the highest active power
    allowed for any reactive power at each voltage,
        min(available, sqrt(100^2 - Q^2), Volt-Watt cap),
    coloured by the limit that sets it: Volt-VAr circle (violet), Volt-Watt cap
    (indigo), the sun (orange, nothing curtailed). The circle is a dome over Q;
    the Volt-Watt cap is a ramp that slices it flat from 253 V upwards.

    With `limits` (reference_cases.limits_against_voltage) the inverter's path
    with Q on the curve is drawn on the surface (green), and the Volt-VAr /
    Volt-Watt set-points are marked on the floor.

    In a notebook, `%matplotlib widget` (ipympl) lets you rotate the view.
    Returns the matplotlib figure.
    """
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colours = {
        # Light violet for the circle, dark indigo for Volt-Watt: the two
        # mechanism colours are close, so they differ in strength as well.
        "circle": to_rgba(palette.MECHANISM["voltvar"], 0.30),
        "volt_watt": to_rgba(palette.MECHANISM["voltwatt"], 0.85),
        "circle_and_volt_watt": to_rgba(palette.MECHANISM["voltwatt"], 0.85),
        "none": to_rgba(palette.QUANTITY["potential"], 0.35),
        "unknown": to_rgba(palette.OTHER, 0.3),
    }
    face_colours = [
        [colours[label] for label in row] for row in surface["binding_limit"]
    ]

    figure = pyplot.figure(figsize=(10, 7.5))
    axis = figure.add_subplot(projection="3d")
    axis.plot_surface(
        surface["voltage"],
        surface["reactive_power_percent"],
        surface["maximum_active_power_percent"],
        facecolors=face_colours,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
    )

    legend_items = [
        Patch(color=colours["circle"], label="Power circle limit sets P (Volt-VAr)"),
        Patch(color=colours["volt_watt"], label="Volt-Watt cap sets P"),
        Patch(color=colours["none"], label="Sun sets P (nothing curtailed)"),
    ]
    if limits is not None:
        # Drawn 1 point above the surface so it is not hidden by it.
        axis.plot(
            limits["voltage"],
            limits["volt_var_curve_percent"],
            limits["expected_active_power_percent"] + 1.0,
            color=palette.QUANTITY["P"],
            linewidth=3,
            zorder=10,
        )
        legend_items.append(
            Line2D(
                [],
                [],
                color=palette.QUANTITY["P"],
                linewidth=3,
                label="Inverter path: Q on the curve, P = lowest limit",
            )
        )
        lowest_reactive = float(surface["reactive_power_percent"].min())
        highest_reactive = float(surface["reactive_power_percent"].max())
        for voltage, colour, style in (
            (_VOLT_VAR["V3"], palette.MECHANISM["voltvar"], "--"),
            (_VOLT_VAR["V4"], palette.MECHANISM["voltvar"], "--"),
            (_VOLT_WATT["V1"], palette.MECHANISM["voltwatt"], "-."),
            (_VOLT_WATT["V2"], palette.MECHANISM["voltwatt"], "-."),
        ):
            axis.plot(
                [voltage, voltage],
                [lowest_reactive, highest_reactive],
                [0, 0],
                color=colour,
                linestyle=style,
                linewidth=1,
            )
        legend_items += [
            Line2D(
                [],
                [],
                color=palette.MECHANISM["voltvar"],
                linestyle="--",
                label=f"Volt-VAr {_VOLT_VAR['V3']:.0f} V start, {_VOLT_VAR['V4']:.0f} V full (floor)",
            ),
            Line2D(
                [],
                [],
                color=palette.MECHANISM["voltwatt"],
                linestyle="-.",
                label=f"Volt-Watt {_VOLT_WATT['V1']:.0f} V start, {_VOLT_WATT['V2']:.0f} V floor (floor)",
            ),
        ]

    axis.set_xlabel("Voltage (V)")
    axis.set_ylabel("Reactive power (% of rating)\n+ supply / − absorb")
    axis.set_zlabel("Highest active power (% of rating)")
    axis.set_zlim(0, 105)
    axis.view_init(elev=elevation, azim=azimuth)
    axis.legend(handles=legend_items, loc="upper left", fontsize=8, frameon=False)
    axis.set_title(
        title
        or f"Active power allowed for each voltage and reactive power ({surface['available_percent']:.0f}% available)"
    )
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# Site-day joint panel (notebook 03)
# ---------------------------------------------------------------------------
# State colours come from standard_plots/lib/palette.py.
#: Volt-VAr state: (face colour, hatch, legend label).
VOLT_VAR_STATE_LEGEND = {
    "not_required": (
        palette.STATUS["not_exposed"],
        None,
        "not required (no response needed, and none given wrongly)",
    ),
    "conformant": (
        palette.STATUS["conformant"],
        None,
        "conformant (response required and given)",
    ),
    "nonconformant": (
        palette.STATUS["nonconformant"],
        None,
        "non-conformant (Q outside the accepted band)",
    ),
}
#: Volt-Watt state: (face colour, hatch, legend label); "not_exposed" is left blank.
VOLT_WATT_STATE_LEGEND = {
    "not_required": (
        palette.VOLTWATT_CATEGORY["sun_limited"],
        None,
        "not required (estimate at or below the ceiling with tolerances)",
    ),
    "unknown": (
        palette.VOLTWATT_CATEGORY["no_counterfactual"],
        None,
        "unknown (no estimate; P at or below the ceiling)",
    ),
    "conformant": (
        palette.STATUS["conformant"],
        None,
        "conformant (estimate above the ceiling; P held at or below it)",
    ),
    "nonconformant_confirmed": (
        palette.STATUS["nonconformant"],
        None,
        "non-conformant, confirmed (P above the ceiling; estimate above it too)",
    ),
    "nonconformant_measured_only": (
        palette.STATUS["nonconformant"],
        "///",
        "non-conformant, measured only (P above the ceiling; estimate below it or missing)",
    ),
}
_LEGEND_BOX = {
    "frameon": True,
    "framealpha": 1.0,
    "edgecolor": "#BDBDBD",
    "fancybox": False,
    "fontsize": 7.5,
    "loc": "upper left",
}


def _move_legend_below(axis, extra_handles=(), ncol=3, gap=-0.10):
    """Take the legend a standard panel drew inside the axis, add our entries, redraw it boxed underneath."""
    legend = axis.get_legend()
    handles, labels = [], []
    if legend is not None:
        handles = list(legend.legend_handles)
        labels = [text.get_text() for text in legend.get_texts()]
        legend.remove()
    for handle in extra_handles:
        handles.append(handle)
        labels.append(handle.get_label())
    axis.legend(handles, labels, bbox_to_anchor=(0.0, gap), ncol=ncol, **_LEGEND_BOX)


def plot_site_day_joint(
    assessed_day: pandas.DataFrame,
    day_frame: pandas.DataFrame,
    day_info: dict,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    estimate_label: str = "Available power estimate (Stage 1 GHI model; never below measured P)",
):
    """
    One site-day, four panels sharing time. The first three ARE the standard
    plots' panels (standard_plots/lib/a_site_day.py: panel_voltage,
    panel_active_power, panel_reactive_power, same colours and styles), with
    the joint additions drawn on top:

    1. Voltage: the standard panel, unchanged.
    2. Active power: the standard panel (P, Volt-Watt curve, permitted ceiling
       band, 20% gate, 100% rating), plus
         - power circle limit: room left for P after the measured Q (Volt-VAr colour, dashed);
         - expected P: what P should be, min(available, circle, cap), or without
           the estimate min(measured P, circle, cap) (black, dash-dot).
    3. Reactive power: the standard panel (Q, accepted band at measured P,
       Volt-VAr curve, zone strip), plus
         - the accepted band at the expected P (black, dash-dot edges).
    4. State strips: Volt-VAr state (at the P chosen in settings.volt_var_band_power)
       and Volt-Watt state (blank = not exposed); colours from the palette.

    day_frame, day_info: the standard loader's output for the same site-day
    (standard_plots.lib.sources.load_local). The standard panels use the
    rating and tolerances recorded on assessed_day (the settings it was assessed
    with), like the joint additions and the states.
    Each panel's legend is boxed underneath it. When saving, use
    figure.savefig(path, bbox_inches="tight").
    estimate_label: legend text for the available-power estimate line.
    Returns the matplotlib figure.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from standard_plots.lib import a_site_day
    from vv_vw_joint.lib.summaries import band_power, volt_var_columns

    joint = assessed_day.sort_values("t_aest")

    # The standard panels use the same rating and tolerances as the assessment.
    first = joint.iloc[0]
    standard_day = a_site_day.prepare(day_frame, float(first["rating"]), day_info)
    standard_volt_var = a_site_day.assess_voltvar(
        standard_day,
        tol=float(first["reactive_power_tolerance"]),
        p_tol=float(first["active_power_tolerance"]),
        v_tol=float(first["voltage_tolerance"]),
    )
    standard_volt_watt = a_site_day.assess_voltwatt(
        standard_day,
        p_tol=float(first["active_power_tolerance"]),
        v_tol=float(first["voltage_tolerance"]),
    )
    time = pandas.to_datetime(joint["t_aest"])
    rating = joint["rating"]

    def percent(column):
        return 100.0 * joint[column] / rating

    chosen_band_power = band_power(joint)
    volt_var_state_column = volt_var_columns(chosen_band_power)["state"]

    figure, (voltage_axis, active_axis, reactive_axis, state_axis) = pyplot.subplots(
        4,
        1,
        figsize=figsize or (12, 17),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.3, 2.0, 2.4, 0.5]},
    )

    # 1. Voltage (standard panel).
    a_site_day.panel_voltage(voltage_axis, standard_day, "operational")
    _move_legend_below(voltage_axis, ncol=4, gap=-0.08)

    # 2. Active power (standard panel + joint additions).
    a_site_day.panel_active_power(
        active_axis, standard_day, vw=standard_volt_watt, gate=True
    )
    (circle_line,) = active_axis.plot(
        time,
        percent("circle_limit"),
        color=palette.MECHANISM["voltvar"],
        linestyle="--",
        linewidth=1.0,
        zorder=5,
        label="Power circle limit: room for P after measured Q (Volt-VAr)",
    )
    if joint["available_power_estimate"].notna().any():
        active_axis.plot(
            time,
            percent("available_power_estimate"),
            color=palette.QUANTITY["potential"],
            linestyle="--",
            linewidth=1.2,
            zorder=3,
        )
        expected_column, expected_label = (
            "expected_active_power",
            "Expected P = min(available, power circle limit, Volt-Watt cap)",
        )
        # The joint loss (available - expected P), coloured by the limit that
        # sets P (binding limit, the headline attribution).
        available_percent = percent("available_power")
        expected_percent = percent("expected_active_power")
        losing = (available_percent > expected_percent + 1e-9).fillna(False)
        binding = joint["binding_limit"].astype(str)
        volt_var_binds = losing & binding.isin(["circle", "circle_and_volt_watt"])
        volt_watt_binds = losing & (binding == "volt_watt")
        active_axis.fill_between(
            time,
            expected_percent,
            available_percent,
            where=volt_var_binds.to_numpy(),
            step="mid",
            facecolor=palette.MECHANISM["voltvar"],
            alpha=0.35,
            linewidth=0,
            zorder=2,
        )
        active_axis.fill_between(
            time,
            expected_percent,
            available_percent,
            where=volt_watt_binds.to_numpy(),
            step="mid",
            facecolor=palette.MECHANISM["voltwatt"],
            edgecolor=palette.MECHANISM["voltwatt"],
            alpha=0.25,
            hatch="\\\\",
            linewidth=0,
            zorder=2,
        )
        extra = [
            Line2D(
                [],
                [],
                color=palette.QUANTITY["potential"],
                linestyle="--",
                label=estimate_label,
            ),
            Patch(
                facecolor=palette.MECHANISM["voltvar"],
                alpha=0.35,
                label="Curtailment required, set by the power circle limit (Volt-VAr)",
            ),
            Patch(
                facecolor=palette.MECHANISM["voltwatt"],
                edgecolor=palette.MECHANISM["voltwatt"],
                alpha=0.25,
                hatch="\\\\",
                label="Curtailment required, set by the Volt-Watt cap",
            ),
        ]
    else:
        expected_column, expected_label = (
            "expected_active_power_without_estimate",
            "Expected P without estimate = min(measured P, power circle limit, Volt-Watt cap)",
        )
        extra = []
    (expected_line,) = active_axis.plot(
        time,
        percent(expected_column),
        color=palette.REFERENCE["required"],
        linestyle="-.",
        linewidth=1.2,
        zorder=6,
        label=expected_label,
    )
    _move_legend_below(
        active_axis, [circle_line, expected_line] + extra, ncol=3, gap=-0.06
    )

    # 3. Reactive power (standard panel + band at expected P).
    a_site_day.panel_reactive_power(reactive_axis, standard_day, standard_volt_var)
    for edge in (
        "volt_var_band_lower_expected_power",
        "volt_var_band_upper_expected_power",
    ):
        reactive_axis.plot(
            time,
            percent(edge),
            color=palette.REFERENCE["required"],
            linestyle="-.",
            linewidth=0.8,
            zorder=3,
        )
    # The standard panel leaves room below the data for its in-panel legend;
    # the legend now sits underneath, so trim the y-range back to the data.
    lowest_reactive = numpy.nanmin(
        [
            percent("reactive_power").min(),
            percent("volt_var_band_lower_measured_power").min(),
            percent("volt_var_band_lower_expected_power").min(),
            -70.0,
        ]
    )
    reactive_axis.set_ylim(bottom=lowest_reactive - 5.0)
    expected_band = Line2D(
        [],
        [],
        color=palette.REFERENCE["required"],
        linestyle="-.",
        label="Accepted band at expected P (Volt-Watt applied): edges",
    )
    _move_legend_below(reactive_axis, [expected_band], ncol=2, gap=-0.05)

    # 4. State strips.
    width = pandas.Timedelta(minutes=5)
    for row, column, legend in (
        (1, volt_var_state_column, VOLT_VAR_STATE_LEGEND),
        (0, "volt_watt_state", VOLT_WATT_STATE_LEGEND),
    ):
        for state, (colour, hatch, _) in legend.items():
            mask = (joint[column] == state).to_numpy()
            if mask.any():
                state_axis.bar(
                    time[mask],
                    0.8,
                    width=width,
                    bottom=row + 0.1,
                    color=colour,
                    hatch=hatch,
                    edgecolor=palette.REFERENCE["text_dark"] if hatch else colour,
                    align="edge",
                    linewidth=0,
                )
    state_axis.set_yticks([0.5, 1.5])
    state_axis.set_yticklabels(
        ["Volt-Watt", f"Volt-VAr\n(at {chosen_band_power} P)"], fontsize=8
    )
    state_axis.set_ylim(0, 2)
    state_axis.set_title(
        "States (Volt-Watt blank: not exposed)", fontsize=9, loc="left"
    )
    a_site_day._time_axis(state_axis)
    state_handles = [
        Patch(facecolor=colour, hatch=hatch, label=f"Volt-VAr: {label}")
        for colour, hatch, label in VOLT_VAR_STATE_LEGEND.values()
    ] + [
        Patch(
            facecolor=colour,
            hatch=hatch,
            edgecolor=palette.REFERENCE["text_dark"] if hatch else colour,
            label=f"Volt-Watt: {label}",
        )
        for colour, hatch, label in VOLT_WATT_STATE_LEGEND.values()
    ]
    state_axis.legend(
        handles=state_handles, bbox_to_anchor=(0.0, -0.55), ncol=2, **_LEGEND_BOX
    )

    figure.suptitle(
        title or "Joint Volt-VAr / Volt-Watt day", x=0.07, ha="left", fontsize=10.5
    )
    return figure


# ---------------------------------------------------------------------------
# Orientation fit (pvlib pilot, notebook 05)
# ---------------------------------------------------------------------------
def plot_orientation_fit(
    site_observations: pandas.DataFrame,
    fitted: dict,
    site: dict,
    settings=None,
    days: int = 3,
    title: str | None = None,
):
    """
    One site's orientation fit: (a) measured against modelled power on the fit
    observations, with the 1:1 line; (b) the `days` days with the most fit
    observations: measured power (all readings of the hours used, dots) and
    the fitted clear-sky model over the whole day (line).
    """
    from vv_vw_joint.lib import orientation

    settings = settings or orientation.PAPER
    latitude, longitude = float(site["site_latitude"]), float(site["site_longitude"])
    inputs = orientation.clear_sky_inputs(
        site_observations["t_aest"], latitude, longitude, settings
    )
    scale = fitted["effective_capacity_kw"] / 1000.0
    modelled = (
        orientation.plane_of_array(
            inputs, fitted["tilt"], fitted["azimuth"], settings.albedo
        )
        * scale
    )
    figure, (scatter_axis, day_axis) = pyplot.subplots(
        1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 2]}
    )
    measured = site_observations["active_power"].to_numpy()
    scatter_axis.scatter(
        modelled, measured, s=4, alpha=0.3, color=palette.QUANTITY["P"], linewidths=0
    )
    top = float(numpy.nanmax([measured.max(), modelled.max()])) * 1.05
    scatter_axis.plot(
        [0, top], [0, top], color=palette.REFERENCE["required"], ls="--", lw=1
    )
    scatter_axis.set_xlim(0, top)
    scatter_axis.set_ylim(0, top)
    scatter_axis.set_xlabel("Modelled power, clear-sky fit (kW)")
    scatter_axis.set_ylabel("Measured active power (kW)")
    scatter_axis.set_title(f"(a) Fit observations, R² = {fitted['r_squared']:.2f}")

    busiest = site_observations["day"].value_counts().head(days).index.sort_values()
    for number, day in enumerate(busiest):
        stamps = pandas.date_range(day, periods=288, freq="5min")
        day_inputs = orientation.clear_sky_inputs(stamps, latitude, longitude, settings)
        curve = (
            orientation.plane_of_array(
                day_inputs, fitted["tilt"], fitted["azimuth"], settings.albedo
            )
            * scale
        )
        offset = pandas.Timedelta(days=number)
        hours = (stamps - stamps[0] + offset) / pandas.Timedelta(hours=1)
        day_axis.plot(
            hours,
            curve,
            color=palette.REFERENCE["fit"],
            lw=1.2,
            label="Fitted clear-sky model" if number == 0 else None,
        )
        on_day = site_observations.loc[site_observations["day"] == day]
        observed = (
            pandas.to_datetime(on_day["t_aest"]) - stamps[0] + offset
        ) / pandas.Timedelta(hours=1)
        day_axis.scatter(
            observed,
            on_day["active_power"],
            s=6,
            color=palette.QUANTITY["P"],
            label="Measured active power (fit hours)" if number == 0 else None,
        )
    day_axis.set_xlabel(
        f"Hours from the start of the first day shown ({days} days, AEST)"
    )
    day_axis.set_ylabel("Active power (kW)")
    day_axis.set_title(
        f"(b) Tilt {fitted['tilt']:.0f}°, azimuth {fitted['azimuth']:.0f}° "
        f"(clockwise from north), C_eff {fitted['effective_capacity_kw']:.2f} kW"
    )
    day_axis.legend()
    _move_legend_below(day_axis, ncol=2, gap=-0.18)
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# Available-power estimates for one site-day (pvlib pilot, notebooks 06-07)
# ---------------------------------------------------------------------------
#: Line styles of the estimates (Stage 1 orange, pvlib reddish purple).
ESTIMATE_STYLES = {
    "stage1_ghi": {
        "color": palette.QUANTITY["potential"],
        "ls": "-",
        "label": "Stage 1 GHI model (never below measured P)",
    },
    "pvlib_bom_raw": {
        "color": palette.REFERENCE["fit"],
        "ls": "-",
        "label": "pvlib + BoM, raw",
    },
    "pvlib_bom": {
        "color": palette.REFERENCE["fit"],
        "ls": "--",
        "label": "pvlib + BoM, floored at measured P",
    },
}


#: Voltage in grey here: the palette's vermilion is too close to Stage 1's orange.
_VOLTAGE_GREY = "#7F7F7F"


def plot_estimates_day(
    day_intervals: pandas.DataFrame,
    estimates: dict,
    title: str | None = None,
    show_voltage: bool = True,
):
    """
    One site-day: measured active power, the rating, and each available-power
    estimate in `estimates` (name -> site_id, t_aest, available_power_estimate;
    styles from ESTIMATE_STYLES), with the site voltage on a second axis.
    """
    figure, axis = pyplot.subplots(figsize=(11, 4.5))
    times = pandas.to_datetime(day_intervals["t_aest"])
    axis.plot(
        times,
        day_intervals["active_power"],
        color=palette.QUANTITY["P"],
        lw=1.6,
        label="Measured active power",
    )
    axis.axhline(
        float(day_intervals["rating"].iloc[0]),
        color=palette.QUANTITY["S"],
        ls=":",
        lw=1,
        label="Rating",
    )
    for name, frame in estimates.items():
        style = ESTIMATE_STYLES.get(
            name, {"color": palette.OTHER, "ls": "-", "label": name}
        )
        # on the day's 5-minute stamps, so gaps (no estimate) break the line
        on_day = (
            frame.drop_duplicates("t_aest")
            .set_index("t_aest")["available_power_estimate"]
            .reindex(pandas.DatetimeIndex(times))
        )
        axis.plot(
            on_day.index,
            on_day.to_numpy(),
            color=style["color"],
            ls=style["ls"],
            lw=1.3,
            label=f"Available power estimate: {style['label']}",
        )
    axis.set_ylabel("Active power (kW)")
    axis.set_xlabel("Time (AEST)")
    axis.set_ylim(bottom=0)
    handles, labels = axis.get_legend_handles_labels()
    if show_voltage:
        voltage_axis = axis.twinx()
        voltage_axis.plot(
            times, day_intervals["voltage"], color=_VOLTAGE_GREY, lw=0.8, alpha=0.8
        )
        voltage_axis.axhline(253.0, color=palette.REFERENCE["threshold"], ls=":", lw=1)
        voltage_axis.set_ylabel("Voltage (V); dotted: 253 V")
        handles.append(
            pyplot.Line2D([], [], color=_VOLTAGE_GREY, lw=0.8, label="Voltage")
        )
        labels.append("Voltage")
    axis.legend(handles, labels, bbox_to_anchor=(0.0, -0.15), ncol=2, **_LEGEND_BOX)
    if title:
        axis.set_title(title)
    figure.tight_layout()
    return figure
