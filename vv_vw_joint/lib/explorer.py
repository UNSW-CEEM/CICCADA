"""
Site-and-day explorer helpers (notebook 03).
==============================================================================

    candidate_site_days(site_days, exposure_group, volt_var_outcome, volt_watt_outcome)
        filter summaries.site_day_table to the kind of day you want to look at
    day_table(assessed_day)
        one row per timestamp, readable column names, powers in % of the rating:
        what was measured, what each mode required, whether it was met, and
        the flags
    save_day_table(table, site_id, day)
        writes the table to %LOCALAPPDATA%/ciccada/vv_vw_joint/day_tables/ (xlsx),
        outside the repository (it holds a site ID and site-level results)

Site IDs are never written in code or in the repository: they come from the
data (the site-day table) or from %LOCALAPPDATA%/ciccada/example_sites.json.
"""

from __future__ import annotations

import pandas

from vv_vw_joint.lib import _paths
from vv_vw_joint.lib.attribution import attribute_curtailment

EXPOSURE_GROUPS = ("volt_var_only", "both_exposed", "neither")
DAY_OUTCOMES = ("conformant", "non-conformant", "not exposed")


def candidate_site_days(
    site_days: pandas.DataFrame,
    exposure_group: str | None = "both_exposed",
    volt_var_outcome: str | None = None,
    volt_watt_outcome: str | None = None,
    cohort: str | None = None,
    minimum_volt_watt_exposed: int = 0,
) -> pandas.DataFrame:
    """
    Site-days matching the choices (None = any), most exposed first:
    exposure_group in EXPOSURE_GROUPS; outcomes in DAY_OUTCOMES; cohort '1P' / '3P'.
    """
    selection = site_days
    if exposure_group is not None:
        selection = selection.loc[selection["exposure_group"] == exposure_group]
    if volt_var_outcome is not None:
        selection = selection.loc[selection["volt_var_day_outcome"] == volt_var_outcome]
    if volt_watt_outcome is not None:
        selection = selection.loc[
            selection["volt_watt_day_outcome"] == volt_watt_outcome
        ]
    if cohort is not None:
        selection = selection.loc[selection["cohort"] == cohort]
    selection = selection.loc[
        selection["n_volt_watt_exposed"] >= minimum_volt_watt_exposed
    ]
    return selection.sort_values(
        ["n_volt_watt_exposed", "n_zone_a"], ascending=False
    ).reset_index(drop=True)


def _percent(values, rating):
    return 100.0 * values / rating


def day_table(assessed_day: pandas.DataFrame) -> pandas.DataFrame:
    """
    One row per timestamp of one site-day (joint_state.assess_intervals output),
    with readable names. Powers in % of the rating; reactive power in
    generator convention (+ supplying, - absorbing).
    """
    rating = assessed_day["rating"]
    table = pandas.DataFrame(
        {
            "time (AEST)": pandas.to_datetime(assessed_day["t_aest"]).dt.strftime(
                "%H:%M"
            ),
            "valid": assessed_day["valid"],
            "voltage (V)": assessed_day["voltage"].round(1),
            "active power P (%)": _percent(assessed_day["active_power"], rating).round(
                1
            ),
            "reactive power Q (%)": _percent(
                assessed_day["reactive_power"], rating
            ).round(1),
            "apparent power S (%)": _percent(
                (
                    assessed_day["active_power"] ** 2
                    + assessed_day["reactive_power"] ** 2
                )
                ** 0.5,
                rating,
            ).round(1),
            # Volt-VAr
            "Volt-VAr zone": assessed_day["volt_var_zone"],
            "Volt-VAr curve Q (%)": _percent(
                assessed_day["volt_var_curve"], rating
            ).round(1),
            "accepted Q at measured P: low (%)": _percent(
                assessed_day["volt_var_band_lower_measured_power"], rating
            ).round(1),
            "accepted Q at measured P: high (%)": _percent(
                assessed_day["volt_var_band_upper_measured_power"], rating
            ).round(1),
            "Volt-VAr category": assessed_day["volt_var_category"],
            "Volt-VAr state": assessed_day["volt_var_state"],
            "accepted Q at expected P: low (%)": _percent(
                assessed_day["volt_var_band_lower_expected_power"], rating
            ).round(1),
            "accepted Q at expected P: high (%)": _percent(
                assessed_day["volt_var_band_upper_expected_power"], rating
            ).round(1),
            "Volt-VAr category at expected P": assessed_day[
                "volt_var_category_at_expected_power"
            ],
            "Volt-Watt changed the Volt-VAr band": assessed_day[
                "volt_watt_changed_volt_var_band"
            ],
            "Volt-VAr conformant if Volt-Watt had acted": assessed_day[
                "volt_var_conformant_if_volt_watt_had_acted"
            ],
            # Volt-Watt
            "Volt-Watt cap, no tolerance (%)": _percent(
                assessed_day["volt_watt_cap"], rating
            ).round(1),
            "Volt-Watt ceiling, with tolerances (%)": _percent(
                assessed_day["volt_watt_ceiling"], rating
            ).round(1),
            "Volt-Watt state": assessed_day["volt_watt_state"],
            # Joint
            "circle limit (%)": _percent(assessed_day["circle_limit"], rating).round(1),
            "available power, estimate (%)": _percent(
                assessed_day["available_power_estimate"], rating
            ).round(1),
            "clipped power (%)": _percent(assessed_day["clipped_power"], rating).round(
                1
            ),
            "expected P (%)": _percent(
                assessed_day["expected_active_power"], rating
            ).round(1),
            "expected P without estimate (%)": _percent(
                assessed_day["expected_active_power_without_estimate"], rating
            ).round(1),
            "limit that sets P": assessed_day["binding_limit"],
            # Flags
            "trip suspected": assessed_day["trip_suspect"],
            "off after trip": assessed_day["off_after_trip"],
            "ramp after trip": assessed_day["ramp_after_trip"],
            "active-power priority suspected": assessed_day[
                "active_power_priority_suspect"
            ],
        }
    )
    if assessed_day["available_power"].notna().any():
        split = attribute_curtailment(
            assessed_day["available_power"].to_numpy(dtype=float),
            assessed_day["circle_limit"].to_numpy(dtype=float),
            assessed_day["volt_watt_cap"].to_numpy(dtype=float),
            measured_active_power=assessed_day["active_power"].to_numpy(dtype=float),
            circle_for_alone=assessed_day[
                "circle_limit_required_reactive_power"
            ].to_numpy(dtype=float),
            rating=rating.to_numpy(dtype=float),
        )
        split.index = assessed_day.index
        for label, column in (
            ("curtailment required (%)", "joint_loss"),
            ("  set by Volt-VAr, binding (%)", "binding_limit_volt_var_loss"),
            ("  set by Volt-Watt, binding (%)", "binding_limit_volt_watt_loss"),
            ("Volt-VAr alone (%)", "volt_var_alone_loss"),
            ("Volt-Watt alone (%)", "volt_watt_alone_loss"),
            ("over-curtailment, P below expected (%)", "over_curtailment"),
            (
                "should have curtailed, P above expected (%)",
                "should_have_curtailed_but_did_not",
            ),
        ):
            table[label] = _percent(split[column], rating).round(1)
    return table


def save_day_table(
    table: pandas.DataFrame, site_id, day: str, summary: dict | None = None
):
    """
    Save the day table (and an optional one-row summary sheet) as xlsx in
    %LOCALAPPDATA%/ciccada/vv_vw_joint/day_tables/. Returns the path.
    """
    folder = _paths.output_directory("day_tables", create=True)
    path = folder / f"day_table_{site_id}_{day}.xlsx"
    with pandas.ExcelWriter(path) as writer:
        table.to_excel(writer, sheet_name="timestamps", index=False)
        if summary:
            pandas.DataFrame([summary]).T.rename(columns={0: "value"}).to_excel(
                writer, sheet_name="site summary"
            )
    return path
