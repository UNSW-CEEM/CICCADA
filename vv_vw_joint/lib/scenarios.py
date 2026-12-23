"""
What-if scenarios for one site (notebook 03, section 6).

A scenario is the notebook's settings and estimate with some choices changed:
tolerances, the voltage at the inverter terminals (an offset from the meter),
the rating, the available-power estimate (another source, or scaled), and how
Volt-Watt intervals are counted (counting rule x limit). The baseline is the
notebook's own choices with the headline Volt-Watt counting. Nothing here
writes to disk; the saved month tables are not touched.

Volt-Watt cells (exposed intervals, against the limit chosen):
    A = output above the limit, B = at or below it;
    1 = estimate above the limit, 2 = at or below it, 3 = no estimate.

Counting rules (VOLT_WATT_COUNTING_RULES):
    required_response  failures A1 A2 A3, passes B1            (ours, headline)
    milestone3_ghi     failures A1 A2 A3, passes B1 B3         (Milestone #3 GHI table)
    all_exposed        failures A1 A2 A3, passes B1 B2 B3      (his basic table)
    estimate_only      failures A1,       passes B1
Limits (VOLT_WATT_LIMITS):
    ours        curve read 2.3 V lower (voltage tolerance) + P tolerance; exposed
                where the ceiling is below the rating (above 255.65 V by default);
                estimate capped at the rating
    milestone3  curve at the voltage + 4% of the rating, every interval above
                253 V (Milestone #3); estimate not capped
The Milestone #3 rule = milestone3_ghi on the milestone3 limit, with no
minimum. With a voltage offset, both limits use the offset voltage.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy
import pandas

from vv_vw_joint.lib import (
    _paths,  # noqa: F401  (puts bms_sa_review on sys.path)
    curtailment,
    data,
    estimate,
    explorer,
    joint_state,
    summaries,
)
from vv_vw_joint.lib.settings import JointSettings

CELLS = ("A1", "A2", "A3", "B1", "B2", "B3")

VOLT_WATT_COUNTING_RULES = {
    "required_response": {
        "failures": ("A1", "A2", "A3"),
        "passes": ("B1",),
        "minimum_on": ("A1", "B1"),
        "description": "failures A1+A2+A3, passes B1 (ours, the headline)",
    },
    "milestone3_ghi": {
        "failures": ("A1", "A2", "A3"),
        "passes": ("B1", "B3"),
        "minimum_on": None,
        "description": "failures A1+A2+A3, passes B1+B3 (Milestone #3 GHI table)",
    },
    "all_exposed": {
        "failures": ("A1", "A2", "A3"),
        "passes": ("B1", "B2", "B3"),
        "minimum_on": None,
        "description": "failures A1+A2+A3, passes B1+B2+B3 (Milestone #3 basic table)",
    },
    "estimate_only": {
        "failures": ("A1",),
        "passes": ("B1",),
        "minimum_on": ("A1", "B1"),
        "description": "failures A1, passes B1 (only intervals with an estimate)",
    },
}

VOLT_WATT_LIMITS = {
    "ours": "curve read 2.3 V lower + P tolerance; exposed above the tolerant start",
    "milestone3": "curve at the voltage + 4% of the rating; every interval above 253 V",
}

#: Scenario choices that are not JointSettings fields.
SCENARIO_ONLY_CHOICES = (
    "estimate_source",
    "estimate_scale",
    "rating_kva",
    "volt_watt_counting",
    "volt_watt_limit",
    "volt_watt_minimum_intervals",
)

#: Settings that change which intervals the loader returns (reload when they differ).
_LOADER_SETTINGS = ("rating_basis", "exclude_export_limited_sites", "data_source")


@dataclass(frozen=True)
class Scenario:
    """Every choice behind one what-if assessment of a site."""

    settings: JointSettings
    estimate_source: str | None = None
    estimate_scale: float = 1.0
    rating_kva: float | None = None
    volt_watt_counting: str = "required_response"
    volt_watt_limit: str = "ours"
    volt_watt_minimum_intervals: int = summaries.VOLT_WATT_MINIMUM_RESPONSE_REQUIRED

    def validate(self) -> "Scenario":
        if self.volt_watt_counting not in VOLT_WATT_COUNTING_RULES:
            raise ValueError(
                f"volt_watt_counting must be one of {tuple(VOLT_WATT_COUNTING_RULES)}"
            )
        if self.volt_watt_limit not in VOLT_WATT_LIMITS:
            raise ValueError(
                f"volt_watt_limit must be one of {tuple(VOLT_WATT_LIMITS)}"
            )
        if not 0.0 < self.estimate_scale <= 3.0:
            raise ValueError("estimate_scale must be in (0, 3]")
        if self.rating_kva is not None and not self.rating_kva > 0:
            raise ValueError("rating_kva must be positive (or None)")
        if self.volt_watt_minimum_intervals < 0:
            raise ValueError("volt_watt_minimum_intervals must be >= 0")
        return self


def baseline(settings: JointSettings, estimate_source: str | None) -> Scenario:
    """The notebook's own choices, with the headline Volt-Watt counting."""
    return Scenario(settings=settings, estimate_source=estimate_source).validate()


def scenario(base: Scenario, **changes) -> Scenario:
    """
    The baseline with some choices changed: any JointSettings field (e.g.
    reactive_power_tolerance, voltage_offset, voltage_offset_at_full_output,
    rating_basis, circle_reactive_power, volt_var_band_power) or a scenario
    choice (SCENARIO_ONLY_CHOICES). Unknown names raise a ValueError.
    """
    setting_names = {field.name for field in fields(JointSettings)}
    unknown = set(changes) - setting_names - set(SCENARIO_ONLY_CHOICES)
    if unknown:
        raise ValueError(
            f"Unknown scenario choices: {sorted(unknown)}. Allowed: the settings "
            f"fields and {SCENARIO_ONLY_CHOICES}."
        )
    setting_changes = {k: v for k, v in changes.items() if k in setting_names}
    other_changes = {k: v for k, v in changes.items() if k not in setting_names}
    return replace(
        base, settings=base.settings.with_changes(**setting_changes), **other_changes
    ).validate()


def describe(base: Scenario, changed: Scenario) -> pandas.DataFrame:
    """The choices that differ between the baseline and the scenario."""

    def flat(item: Scenario) -> dict:
        values = {f"settings.{k}": v for k, v in item.settings.describe().items()}
        # The offset sizes matter only for the offset form chosen.
        used = {
            "scaled_with_current": "voltage_offset_at_full_output",
            "constant": "voltage_offset_constant",
        }.get(item.settings.voltage_offset)
        for name in ("voltage_offset_at_full_output", "voltage_offset_constant"):
            if name != used:
                values[f"settings.{name}"] = "(not used)"
        values.update({name: getattr(item, name) for name in SCENARIO_ONLY_CHOICES})
        return values

    first, second = flat(base), flat(changed)
    rows = [
        {"choice": name, "baseline": first[name], "scenario": second[name]}
        for name in first
        if first[name] != second[name]
    ]
    return pandas.DataFrame(rows, columns=["choice", "baseline", "scenario"])


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------
def load_intervals(month: str, site_id: int, item: Scenario, day: str | None = None):
    """The site's intervals for the month (or one day) with the scenario's loader settings."""
    return data.local_site_intervals(month, item.settings, site_ids=[site_id], day=day)


def _same_loader(first: Scenario, second: Scenario) -> bool:
    return all(
        getattr(first.settings, name) == getattr(second.settings, name)
        for name in _LOADER_SETTINGS
    )


def assess(
    intervals: pandas.DataFrame, item: Scenario, month: str, site_id: int
) -> pandas.DataFrame:
    """Assess the intervals under the scenario (rating, estimate, settings)."""
    frame = intervals.copy()
    if item.rating_kva is not None:
        frame["rating"] = float(item.rating_kva)
    estimate_column = None
    if item.estimate_source is not None:
        if estimate.is_cached(month, item.estimate_source):
            frame = frame.merge(
                estimate.read_estimate(month, [site_id], item.estimate_source),
                on=["site_id", "t_aest"],
                how="left",
            )
            frame["available_power_estimate"] = (
                frame["available_power_estimate"] * item.estimate_scale
            )
            estimate_column = "available_power_estimate"
        else:
            print(
                f"No cached estimate '{item.estimate_source}' for {month}: "
                "assessed without an estimate."
            )
    return joint_state.assess_intervals(frame, item.settings, estimate_column)


def volt_watt_cells(assessed: pandas.DataFrame, limit: str = "ours") -> pandas.Series:
    """
    The Volt-Watt cell (A1..B3) of every interval against the limit chosen;
    None outside its scope (not exposed / not above 253 V) and for invalid
    intervals.
    """
    valid = assessed["valid"].to_numpy(dtype=bool)
    if limit == "milestone3":
        cells = assessed["volt_watt_milestone3_cell"].to_numpy(dtype=object).copy()
        cells[~valid | ~numpy.isin(cells, CELLS)] = None
        return pandas.Series(cells, index=assessed.index, name="volt_watt_cell")
    rating = assessed["rating"].to_numpy(dtype=float)
    ceiling = assessed["volt_watt_ceiling"].to_numpy(dtype=float)
    power = assessed["active_power"].to_numpy(dtype=float)
    available = assessed["available_power"].to_numpy(dtype=float)
    scope = valid & assessed["volt_watt_exposed"].to_numpy(dtype=bool)
    tie = 1e-9 * rating
    with numpy.errstate(invalid="ignore"):
        above = power > ceiling + tie
        missing = numpy.isnan(available)
        estimate_above = ~missing & (available > ceiling + tie)
    cells = numpy.full(len(assessed), None, dtype=object)
    for name, row_mask, column_mask in (
        ("A1", above, estimate_above),
        ("A2", above, ~missing & ~estimate_above),
        ("A3", above, missing),
        ("B1", ~above, estimate_above),
        ("B2", ~above, ~missing & ~estimate_above),
        ("B3", ~above, missing),
    ):
        cells[scope & row_mask & column_mask] = name
    return pandas.Series(cells, index=assessed.index, name="volt_watt_cell")


def counted_as(cells: pandas.Series, rule: str) -> pandas.Series:
    """'failure', 'pass', 'left out' (in scope, not counted) or None (out of scope)."""
    definition = VOLT_WATT_COUNTING_RULES[rule]
    result = pandas.Series(None, index=cells.index, dtype=object)
    in_scope = cells.notna()
    result[in_scope] = "left out"
    result[cells.isin(definition["failures"])] = "failure"
    result[cells.isin(definition["passes"])] = "pass"
    return result


def volt_watt_cell_counts(
    assessed: pandas.DataFrame, limit: str, by
) -> pandas.DataFrame:
    """Counts of the cells per group (columns n_cell_A1..n_cell_B3)."""
    by = list(by)
    frame = assessed[by].copy()
    frame["cell"] = volt_watt_cells(assessed, limit)
    counts = frame.dropna(subset=["cell"]).groupby(by)["cell"].value_counts()
    counts = counts.unstack(fill_value=0) if len(counts) else pandas.DataFrame()
    groups = assessed.groupby(by).size().index
    counts = counts.reindex(groups, fill_value=0)
    for cell in CELLS:
        if cell not in counts.columns:
            counts[cell] = 0
    return counts[list(CELLS)].add_prefix("n_cell_").reset_index()


def volt_watt_rule_metrics(
    counts: pandas.DataFrame, rule: str, minimum_intervals: int
) -> pandas.DataFrame:
    """Failures, counted intervals, failure share and verdict under the rule."""
    definition = VOLT_WATT_COUNTING_RULES[rule]
    counts = counts.copy()
    failures = sum(counts[f"n_cell_{cell}"] for cell in definition["failures"])
    passes = sum(counts[f"n_cell_{cell}"] for cell in definition["passes"])
    counted = failures + passes
    if definition["minimum_on"] is None:
        assessable = counted > 0
    else:
        basis = sum(counts[f"n_cell_{cell}"] for cell in definition["minimum_on"])
        assessable = basis >= minimum_intervals
    share = failures / counted.where(counted > 0)
    counts["volt_watt_rule_failures"] = failures
    counts["volt_watt_rule_counted"] = counted
    counts["volt_watt_rule_failure_share"] = share
    counts["volt_watt_rule_verdict"] = summaries._verdict(share.fillna(1.0), assessable)
    return counts


def _group_results(assessed, item: Scenario, by) -> pandas.DataFrame:
    """Site results, Volt-Watt rule results and curtailment, one row per group."""
    by = list(by)
    results = summaries.site_results(assessed, by=by)
    cells = volt_watt_cell_counts(assessed, item.volt_watt_limit, by)
    results = results.merge(cells, on=by, how="left")
    energy = curtailment.site_curtailment(assessed, item.settings, by=by)
    return results.merge(energy, on=by, how="left", suffixes=("", "_curtailment"))


# ---------------------------------------------------------------------------
# Comparison tables
# ---------------------------------------------------------------------------
CURTAILMENT_ROWS = (
    ("intervals with an estimate", "n_with_estimate", "count"),
    (
        "available energy, estimate capped at the rating (kWh)",
        "available_energy",
        "kwh",
    ),
    ("measured energy (kWh)", "measured_energy", "kwh"),
    ("curtailment required by the two modes (kWh)", "joint_loss", "kwh"),
    ("  set by Volt-VAr, binding limit (kWh)", "binding_limit_volt_var_loss", "kwh"),
    ("  set by Volt-Watt, binding limit (kWh)", "binding_limit_volt_watt_loss", "kwh"),
    ("over-curtailment, P below expected (kWh)", "over_curtailment", "kwh"),
    (
        "should have curtailed, P above expected (kWh)",
        "should_have_curtailed_but_did_not",
        "kwh",
    ),
)


def _value(row: pandas.Series, column: str, kind: str):
    if column not in row or pandas.isna(row[column]):
        return None
    if kind == "count":
        return int(row[column])
    if kind == "share":
        return round(float(row[column]), 3)
    if kind == "kwh":
        return round(float(row[column]), 2)
    return row[column]


def _rule_rows(row: pandas.Series, item: Scenario) -> list:
    rows = [
        ("rule", item.volt_watt_counting),
        ("limit", item.volt_watt_limit),
    ]
    rows += [(f"  {cell}", _value(row, f"n_cell_{cell}", "count")) for cell in CELLS]
    rows += [
        ("failures", _value(row, "volt_watt_rule_failures", "count")),
        ("intervals counted", _value(row, "volt_watt_rule_counted", "count")),
        ("failure share", _value(row, "volt_watt_rule_failure_share", "share")),
        (
            "verdict (failure share <= 10%)",
            _value(row, "volt_watt_rule_verdict", "text"),
        ),
    ]
    return rows


def comparison_table(
    base_row: pandas.Series,
    changed_row: pandas.Series,
    base: Scenario,
    changed: Scenario,
) -> pandas.DataFrame:
    """Baseline against scenario, one labelled row per measure."""
    records = []
    for section, label, column, kind in explorer.SITE_SUMMARY_ROWS:
        if column is None or column == "milestone3_failures":
            continue
        if section == "Volt-Watt":
            section = "Volt-Watt, headline (our limit and counting)"
        records.append(
            (
                section,
                label,
                _value(base_row, column, kind),
                _value(changed_row, column, kind),
            )
        )
    for (label, first), (_, second) in zip(
        _rule_rows(base_row, base), _rule_rows(changed_row, changed), strict=True
    ):
        records.append(
            ("Volt-Watt, counting rule and limit chosen", label, first, second)
        )
    for label, column, kind in CURTAILMENT_ROWS:
        records.append(
            (
                "Curtailment",
                label,
                _value(base_row, column, kind),
                _value(changed_row, column, kind),
            )
        )
    table = pandas.DataFrame(
        records, columns=["section", "measure", "baseline", "scenario"]
    ).set_index(["section", "measure"])
    table["changed"] = [
        "" if (pandas.isna(a) and pandas.isna(b)) or a == b else "*"
        for a, b in zip(table["baseline"], table["scenario"], strict=True)
    ]
    return table


def _with_rule(results: pandas.DataFrame, item: Scenario) -> pandas.DataFrame:
    return volt_watt_rule_metrics(
        results, item.volt_watt_counting, item.volt_watt_minimum_intervals
    )


def compare_day(
    month: str, site_id: int, day: str, base: Scenario, changed: Scenario
) -> dict:
    """
    Assess one site-day under the baseline and the scenario. Returns
    {"choices", "table", "changed_intervals", "baseline_assessed",
    "scenario_assessed"}.
    """
    base_intervals = load_intervals(month, site_id, base, day)
    changed_intervals_input = (
        base_intervals
        if _same_loader(base, changed)
        else load_intervals(month, site_id, changed, day)
    )
    base_assessed = assess(base_intervals, base, month, site_id)
    changed_assessed = assess(changed_intervals_input, changed, month, site_id)
    by = ("site_id", "day")
    base_row = _with_rule(_group_results(base_assessed, base, by), base).iloc[0]
    changed_row = _with_rule(
        _group_results(changed_assessed, changed, by), changed
    ).iloc[0]
    return {
        "choices": describe(base, changed),
        "table": comparison_table(base_row, changed_row, base, changed),
        "changed_intervals": changed_intervals(
            base_assessed, changed_assessed, base, changed
        ),
        "baseline_assessed": base_assessed,
        "scenario_assessed": changed_assessed,
    }


def changed_intervals(
    base_assessed: pandas.DataFrame,
    changed_assessed: pandas.DataFrame,
    base: Scenario,
    changed: Scenario,
) -> pandas.DataFrame:
    """The intervals whose Volt-VAr state or Volt-Watt counting differs."""

    def view(assessed, item, suffix):
        rating = assessed["rating"]
        cells = volt_watt_cells(assessed, item.volt_watt_limit)
        counted = counted_as(cells, item.volt_watt_counting).fillna("not exposed")
        cells = cells.fillna("-")
        return pandas.DataFrame(
            {
                "t_aest": pandas.to_datetime(assessed["t_aest"]),
                "measured voltage (V)": assessed["voltage"].round(1),
                f"voltage assessed (V){suffix}": assessed["assessment_voltage"].round(
                    1
                ),
                f"P (% of rating){suffix}": (
                    100 * assessed["active_power"] / rating
                ).round(1),
                f"Q (% of rating){suffix}": (
                    100 * assessed["reactive_power"] / rating
                ).round(1),
                f"Volt-VAr state{suffix}": assessed["volt_var_state"],
                f"Volt-Watt cell{suffix}": cells,
                f"Volt-Watt counted as{suffix}": counted,
            }
        )

    first = view(base_assessed, base, " baseline")
    second = view(changed_assessed, changed, " scenario").drop(
        columns=["measured voltage (V)"]
    )
    merged = first.merge(second, on="t_aest", how="outer")
    differs = pandas.Series(False, index=merged.index)
    for column in ("Volt-VAr state", "Volt-Watt counted as"):
        left = merged[f"{column} baseline"].astype(str)
        right = merged[f"{column} scenario"].astype(str)
        differs |= left != right
    result = merged.loc[differs].copy()
    result["time (AEST)"] = pandas.to_datetime(result["t_aest"]).dt.strftime("%H:%M")
    return result.drop(columns=["t_aest"]).set_index("time (AEST)")


def compare_months(
    site_id: int, months, base: Scenario, changed: Scenario, progress: bool = True
) -> dict:
    """
    The site's results over one or more months under the baseline and the
    scenario: per month, then pooled (counts added up and every verdict
    recomputed once, as the fleet tables; energies added up). Returns
    {"table": pooled comparison, "by_month": verdicts per month}.
    """
    import time

    base_results, changed_results = [], []
    for month in months:
        started = time.time()
        base_intervals = load_intervals(month, site_id, base)
        if base_intervals.empty:
            if progress:
                print(f"{month}: no intervals for this site")
            continue
        changed_input = (
            base_intervals
            if _same_loader(base, changed)
            else load_intervals(month, site_id, changed)
        )
        by = ("site_id", "month")
        base_results.append(
            _group_results(assess(base_intervals, base, month, site_id), base, by)
        )
        changed_results.append(
            _group_results(assess(changed_input, changed, month, site_id), changed, by)
        )
        if progress:
            print(f"{month}: assessed in {time.time() - started:.0f} s", flush=True)
    if not base_results:
        raise ValueError("The site has no intervals in these months.")
    base_months = pandas.concat(base_results, ignore_index=True)
    changed_months = pandas.concat(changed_results, ignore_index=True)

    def pooled(months_table, item):
        site = summaries.pool_site_results(_site_columns(months_table), by=("site_id",))
        additive = [
            c
            for c in months_table.columns
            if c.startswith("n_cell_")
            or c in {column for _, column, _ in CURTAILMENT_ROWS}
        ]
        sums = months_table.groupby("site_id")[additive].sum().reset_index()
        return _with_rule(site.merge(sums, on="site_id", how="left"), item).iloc[0]

    by_month = pandas.DataFrame(
        {
            "month": base_months["month"],
            "Volt-VAr verdict, baseline": base_months[
                "volt_var_required_response_rate_verdict"
            ],
            "Volt-VAr verdict, scenario": changed_months[
                "volt_var_required_response_rate_verdict"
            ],
            "Volt-Watt verdict, baseline": _with_rule(base_months, base)[
                "volt_watt_rule_verdict"
            ],
            "Volt-Watt verdict, scenario": _with_rule(changed_months, changed)[
                "volt_watt_rule_verdict"
            ],
            "curtailment required (kWh), baseline": base_months["joint_loss"].round(2),
            "curtailment required (kWh), scenario": changed_months["joint_loss"].round(
                2
            ),
            "over-curtailment (kWh), baseline": base_months["over_curtailment"].round(
                2
            ),
            "over-curtailment (kWh), scenario": changed_months[
                "over_curtailment"
            ].round(2),
        }
    ).set_index("month")
    return {
        "table": comparison_table(
            pooled(base_months, base), pooled(changed_months, changed), base, changed
        ),
        "by_month": by_month,
    }


def _site_columns(months_table: pandas.DataFrame) -> pandas.DataFrame:
    """The site-results columns (what pool_site_results expects), without cells and energy."""
    energy = {column for _, column, _ in CURTAILMENT_ROWS} | {"n_valid_curtailment"}
    keep = [
        column
        for column in months_table.columns
        if not column.startswith("n_cell_") and column not in energy
    ]
    return months_table[keep]


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot_day(
    changed_assessed: pandas.DataFrame,
    day_frame: pandas.DataFrame,
    day_info: dict,
    changed: Scenario,
    title: str | None = None,
    figsize: tuple[int, int] | None = None,
):
    """
    The joint panel for the scenario. With a voltage offset, the panels use the
    voltage at the inverter terminals (so bands, ceiling and zones match the
    states) and the measured voltage is drawn as a thin grey line.
    """
    from vv_vw_joint.lib import plots

    shifted = day_frame.copy()
    offset_on = changed.settings.voltage_offset != "none"
    if offset_on:
        by_time = changed_assessed.set_index(
            pandas.to_datetime(changed_assessed["t_aest"])
        )
        difference = by_time["assessment_voltage"] - by_time["voltage"]
        times = pandas.to_datetime(shifted["t_aest"])
        shifted["V"] = shifted["V"] + times.map(difference).fillna(0.0).to_numpy()
    label = explorer.estimate_label(changed.estimate_source)
    if changed.estimate_scale != 1.0:
        label += f" x {changed.estimate_scale:g}"
    figure = plots.plot_site_day_joint(
        changed_assessed,
        shifted,
        day_info,
        title=title,
        estimate_label=label,
        figsize=(20, 12),
    )
    if offset_on:
        voltage_axis = figure.axes[0]
        ordered = changed_assessed.sort_values("t_aest")
        voltage_axis.plot(
            pandas.to_datetime(ordered["t_aest"]),
            ordered["voltage"],
            color="0.45",
            linewidth=0.8,
            linestyle=":",
            label="measured at the meter (panels use the inverter-terminal voltage)",
        )
        plots._move_legend_below(voltage_axis, ncol=4, gap=-0.08)
    return figure
