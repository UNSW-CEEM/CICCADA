# vv_vw_joint: Volt-VAr and Volt-Watt when both operate at the same time

Joint assessment of the two AS/NZS 4777.2:2020 power-quality response modes
(Australia A settings), which run concurrently (Cl. 3.3.2.1; same priority level
in Table 2.6). For each interval it answers three questions:

1. **Which response is required**, and where one mode changes the other's
   requirement (a Volt-Watt reduction of P lowers the Figure 2.1 minimum, and so
   widens the accepted Volt-VAr band).
2. **Is each mode conformant**, judged against the joint requirement.
3. **How much curtailment does each mode cause**, separately.

The rules are not copied: curves, bands, zones and tolerances are imported from
`bms_sa_review/shared/` (`as4777_curves.py`, `ciccada_config.py`).

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Joint requirement, attribution, tests, notebook 01 (no data) | built |
| 2 | Per-interval states and flags, one month from the local store; notebooks 02 and 03 | built |
| 3 | Curtailment for one month (one bounded estimate pull, asked first); notebook 04 | built; run on January 2025 |
| 3b | pvlib estimate pilot: orientation from power + BoM (notebook 05), estimate (06), comparison with Stage 1 (07) | 05 run on 201 pilot sites; 06 and 07 built (tested on the pilot) |
| 3c | Whole fleet, 2024-2025: pvlib estimate for every site and month (notebook 08), assessment with pvlib_bom and stage1_ghi and pooled verdicts (notebook 09); resumable | built and run (2024-2025) |
| 3d | Breakdowns by site group, de-identified (notebook 10); notebook 03 over all months; new years added to a fleet run (EXTEND in 08, POOLING_PERIODS in 09) | built |
| 4 | Sites conformant to one mode only (both directions); notebook 11 | planned |
| 0 | Reconciling the Volt-VAr curtailment figures (read-only); notebook 00 | planned |
| 5 | Every Solar Analytics month from Athena (asked first): a separate Athena fleet notebook, same library | planned |

## Layout

```
vv_vw_joint/
  lib/
    _paths.py            repository paths; output folder outside the repository
    settings.py          JointSettings + presets (SOLAR_ANALYTICS, OEM_INVERTER, NO_TOLERANCE)
    joint_requirement.py the limits, expected active power, binding limit, bands
    attribution.py       curtailment split between the two modes
    reference_cases.py   xlsx examples, Table G.2, worked examples, voltage sweeps
    data.py              site-interval table: local store (built) and Athena (SQL only, not run)
    estimate.py          available-power estimate: SQL, free size check, guarded pull, cache
    irradiance.py        BoM satellite irradiance (bom_nci.solar): grid points, SQL, free size check,
                         guarded pull, cache, closure check
    orientation.py       tilt, azimuth, effective capacity per site (Huang et al. 2027 clear-sky + Huber),
                         BoM-based hour selection, PVAnalytics cross-check, same-season stability, flags
    pvlib_estimate.py    available power from BoM irradiance + fitted orientation; filters (site gate,
                         clear-sky share, GHI); raw and floored versions registered; accuracy
    estimate_comparison.py  one month assessed once per estimate; cells, verdicts, curtailment side by side
    fleet.py             scale-up: resumable fleet fits, estimates (gate pooled over months),
                         Stage 1 pulls, the assessment of every month and the pooling (notebooks 08, 09)
    breakdowns.py        conformance and curtailment by site group, de-identified (notebook 10)
    scenarios.py         what-if scenarios for one site (notebook 03, section 6): tolerances,
                         voltage offset, estimate, rating, Volt-Watt counting rule x limit
    stage1_variant.py    sensitivity: the Milestone #3 GHI model without rules 3c and 3d (one read-only
                         Athena SELECT on the Stage 1 tables; parity check against stage1_ghi)
    joint_state.py       per-interval state of each mode, cross-mode effects, flags
    summaries.py         site results (conformance frequency, required response rate), site-day table
    pipeline.py          month runs in chunks of sites (with or without the estimate); several months
                         combined into one verdict per site (pooled_site_results); parity check
    curtailment.py       curtailment energy per site and site-day; fleet tables by method, balance, group
    explorer.py          site-days by case, the day table (xlsx), the day's curtailment, site metadata
    plots.py             limits against voltage, 3-D operating surface, site-day joint panel, orientation fit
  notebooks/             orchestrators only (outputs stripped)
    01_joint_requirement_walkthrough.ipynb   rules, no data
    02_local_month_conformance.ipynb         one month, local store (fleet results, parity check)
    03_site_day_explorer.ipynb               group -> site -> day: every timestamp
    04_month_curtailment.ipynb               estimate pull (asked first), curtailment by method, balance, groups
    05_irradiance_and_orientation.ipynb      BoM pull (asked first), fit observations, orientation per site
    06_pvlib_estimate.ipynb                  pvlib estimate for one month, filtered, registered; first accuracy check
    07_estimate_comparison.ipynb             Stage 1 against pvlib (and sensitivities) through the assessment
    08_fleet_estimates.ipynb                 pvlib estimate for every site and month, 2024-2025 (resumable)
    09_fleet_two_years.ipynb                 every month assessed with pvlib_bom and stage1_ghi; pooled verdicts
    10_fleet_breakdowns.ipynb                verdicts and curtailment by install date, manufacturer, DNSP, state, ...
  tests/                 pytest, no data
  site_checks/           git-ignored: scripts that print site-level results
```

## The model, per interval

```
expected active power = min(available power, power circle limit, Volt-Watt cap)
```

- **Available power**: an estimate of what the sun allows (Stage 1 GHI model for
  now; any source with site, time and power can replace it), **capped at the
  rating**. The part above the rating is clipping, reported in its own column
  (`clipped_power`), never as curtailment.
- **Power circle limit** (`circle_limit` in the code): `sqrt(rating² − Q²)`, the room left for P once Q is delivered
  (reactive power priority, Cl. 3.3.2.3). Q is the measured Q by default
  ("as operated"); the curve Q is available, or both.
- **Volt-Watt cap**: the Volt-Watt curve at the voltage (Table 3.6).
- **Binding limit**: the limit that sets P (`none`, `circle`, `volt_watt`,
  `circle_and_volt_watt`, `unknown` without an estimate). The two limits cross at
  about 254.0 V with 100% available.

**Which mode holds P down is decided per interval, not by a voltage threshold.**
For an inverter following the Volt-VAr curve exactly, the circle is the lower
limit below 254.0 V and the Volt-Watt cap above it. But the circle uses the Q the
inverter actually absorbed (by default), so the switch-over point moves. Full sun:

| Voltage | Q the inverter absorbs | Volt-VAr ceiling (circle) | Volt-Watt ceiling | Who holds P down |
|---|---|---|---|---|
| 253.5 V | 45%, on the curve | 89.3% | 94.3% | Volt-VAr (as in the textbook) |
| 253.5 V | 20%, too little | 98.0% | 94.3% | Volt-Watt, even though below 254 V |
| 254.5 V | 60%, too much | 80.0% | 82.9% | Volt-VAr, even though above 254 V |

If the available power is below both ceilings, nothing is curtailed. These rows
are tested (`reference_cases.MEASURED_REACTIVE_POWER_EXAMPLES`).

Figure 2.1 never enters the circle: below 80% P the curve (at most 60% Q) always
fits (`sqrt(1 − 0.6²) = 0.8`); above 80% P Figure 2.1 gives no relaxation.

## Curtailment attribution

| Method | Role | Question |
|---|---|---|
| binding limit | **headline** | Which mode actually held P down? The whole loss goes to the lower limit. |
| each alone | next to the headline | How much would each mode take if the other were off? (curve Q; the two overlap) |
| Volt-VAr first, Volt-Watt first | sensitivities | sequential splits in each order |
| equal sharing | sensitivity | Shapley split: the part both would take is shared |

Also per interval: over-curtailment (P below the expected P), "should have
curtailed but did not" (P above the expected P), and P above the available
estimate (estimate too low).

## Per-interval states (phase 2)

| Mode | States |
|---|---|
| Volt-VAr | `not_required` (zones B, C, D, inside the band), `conformant` (zone A, inside), `nonconformant` (outside, any zone; category kept) |
| Volt-Watt | `not_exposed`, `not_required`, `unknown`, `conformant`, `nonconformant_confirmed`, `nonconformant_measured_only` |
| Volt-Watt, Milestone #3 (comparison only) | `not_in_scope` (V at or below 253 V), `left_out` (estimate at or below the limit), `pass`, `failure`; limit = Volt-Watt curve at the measured V + 4% of the rating; the Milestone #3 GHI table rule |
| Volt-Watt, required response rate with Milestone #3 tolerances (comparison) | our counting rule (failures / (failures + B1), at least 10 intervals with the estimate above the limit) on the Milestone #3 limit; cells A1–B3 per interval in `volt_watt_milestone3_cell` |

Also per interval: the Volt-VAr category at the expected P; whether Volt-Watt
changed the accepted Volt-VAr band; intervals where Volt-VAr would be conformant
if Volt-Watt had lowered P (still non-conformant in the headline, which reads the
band at measured P); flags for suspected trips (high voltage then output to zero), off
after a trip, ramp after a trip (Cl. 4.7), and active-power priority (Q trimmed
instead of P at the rating).

Site results (from `bms_sa_review/shared/vvar_metrics.py`, unchanged): Volt-VAr
**required response rate** (default metric, decided 17 Dec 2026; failure share,
conformant if ≤ 10%) and **conformance frequency** (= 1 − non-conformance
frequency, conformant if ≥ 90%); Volt-Watt required response rate (needs the
estimate) and conformance frequency.

## Data

`data.load_site_intervals(month, settings, source=...)` gives one table of site
totals per 5-minute interval, whatever the source:

- `"local"`: the local Solar Analytics store, `ami_raw_phaseseparate` PV circuits
  (real measured circuits landed from `ts`; only `ami_meter` in that store is
  synthetic). Site totals exactly as `standard_plots/lib/sources.category_counts`
  (mean V, summed P and Q, valid only when every PV circuit reports); checked:
  identical Volt-VAr counts on 116 sites of Jan 2025. The store is a subset of the
  fleet (sites whose circuits passed the AMI selection).
- `"aws"`: Athena SQL from `ts` and `meta_up23c` with the Stage 2 arithmetic.
  Built, not run: needs `allow_athena=True` and a local-against-AWS parity check
  on one month first.

Export-limited sites are dropped as `exclude_export_limited_sites` says.

### Available-power estimate (phase 3)

The Stage 1 GHI estimate (`uncurtailed_P`, kW, site total) from Athena table
`all_uncurtailedpv` (`TABLES` in `ciccada_config`), the table the standard plots
read for one site. `lib/estimate.py`, in three steps so the cost is seen first:

1. `estimate_sql(month, site_ids)`: the two UTC partitions an AEST month touches
   (`year_p`, `month_p`), three columns, the local sites only.
2. `estimate_scan_preview(month)`: free (no query). The table is Iceberg, so
   Glue holds no partitions; the check lists the data files under the two month
   folders on S3 (upper bound), and reads a few Parquet footers for the share of
   the three columns (expected scan).
3. `pull_estimate(month, site_ids, allow_athena=True)`: refuses without
   `allow_athena=True`; writes `cache/estimate_<source>_<month>.parquet` chunk by
   chunk; a cached month is never pulled again.

Pluggable: `register_estimate_file(month, path, source)` adds any other estimate
(`site_id`, `t_aest`, `available_power_estimate` in kW); runs pick it with
`estimate_source=...`. Runs with an estimate are saved under their own names
(`..._estimate_<source>`), with a `site_curtailment` table and curtailment
columns in the site-day table (`lib/curtailment.py`).

### pvlib estimate pilot, step 1: orientation (notebook 05)

Design: project note `pvlib_pilot_design_2026-12-21`. `lib/orientation.py` follows
Huang et al., Solar Energy 321 (2027) 115313, "clear-sky + Huber loss" (Sections
2.2 to 2.4): pvlib Ineichen clear-sky irradiance at the site, Perez-Driesse
transposition, P = POA / 1000 x C_eff, mean Huber loss of the relative residual
(delta 0.1), differential evolution (tilt 0-30 deg, azimuth 0-360 deg, C_eff
60-100% of DC; population 15, 50 generations, tolerance 0.01, seed 42); hours with
GHI >= 250 W/m2, zenith <= 75 deg, direct fraction >= 0.6; days with >= 4 hours,
>= 2 each side of solar noon; >= 100 observations.

Changes because the data differ: the direct fraction and hourly GHI come from the
BoM satellite product (`lib/irradiance.py`, `bom_nci.solar`, 10-minute, with DNI and
DHI) instead of ERA5; power is the site's AC power, one orientation per site (as
conformance is per site); our filters keep out invalid intervals, voltage at or
at or above 253 V (250 V until 21 Dec 2026) and P <= 0. Checks of ours: PVAnalytics `infer_orientation_fit_pvwatts`,
the fit per season and year (the same season compared across years; kept as
information, the stability flag is not raised for now), flags. The Perez-Driesse sky coefficients do not
depend on orientation, so they are computed once per site and the transposition is
a few array operations (`plane_of_array`, tested equal to pvlib's). Orientation is
fitted on all 24 months and reused; the BoM pull is one query per UTC month,
asked first, as the estimate pull.

### pvlib estimate pilot, step 2: the estimate (notebook 06)

`lib/pvlib_estimate.py`: available power = G_POA / 1000 x C_eff, with G_POA from
the BoM GHI, DNI and DHI at the site's grid point (Perez-Driesse, sun position at
the site) and the fitted orientation; 10-minute BoM repeated into the next
5-minute slot (as Stage 1; "interpolate" is the sensitivity). Two sources are
registered: `pvlib_bom_raw` (judges accuracy) and `pvlib_bom` (floored at measured
P, as Stage 1; used in the assessment). Not capped at the rating here: the
curtailment code caps every source. Accuracy is judged on unconstrained intervals
(valid, V < 253 V, 0 < P < 80% of the rating).

Filters (21 Dec 2026; rationale in the project note
`pvlib_estimate_filters_rationale_2026-12-21`): the headline keeps the counterparts
of Stage 1's rules on the site, the sun and the sky (1: site MAPE < 50% on
unconstrained intervals with P >= 20% of the rating, at least 100 of them; 3a:
pvlib clear-sky estimate > 20% of the rating; 3b: BoM GHI > 50 W/m2) and leaves
out the two on measured power (3c P > 5%, 3d P <= clear-sky reference), which
select on the outcome being assessed. Sensitivities: `pvlib_bom_stage1_rules`
(adds 3c, 3d), `pvlib_bom_clear_intervals` (BoM direct fraction >= 0.6),
`pvlib_bom_no_filters`.

### Comparing the estimates (notebook 07)

`lib/estimate_comparison.py` runs the month on the pilot sites once per estimate
(`pipeline.run_month(..., estimate_source=..., run_label=..., site_ids=...)`; a run
on a site list must have a run label, so it never overwrites a whole-month run)
and puts the Volt-Watt cells, rates, verdicts (with site-by-site agreement) and
the energy balance side by side.

Stage 1 sensitivity (`lib/stage1_variant.py`, notebook 07 section 1b): the Milestone #3
GHI model applied with rules 1, 2, 3a, 3b but not 3c and 3d, to match the pvlib
headline. One read-only SELECT on `structured_data_v2_flex_included` and
`pv_ghi_norm_model_v2_flex_included` (no table written, no Stage 1 code changed);
the rows passing 3c and 3d must equal the cached `stage1_ghi` (parity check).
Registered as `stage1_ghi_no_outcome_rules` (floored) and `..._raw`.

Pilots: notebook 05 picks its sites with `SITE_SELECTION`: `"random"` (200 sites
plus the example sites, tag `pilot200_seed42`) or `"volt_watt_exposed"` (sites
with at least 10 Volt-Watt-exposed intervals in the month's whole run, tag
`volt_watt_exposed10`). Notebooks 06 and 07 follow with `FIT_TAG`. Registered
pvlib estimates add up across pilots (a rebuilt site's rows are replaced, other
sites are kept).

## Settings and tolerances

| Preset | Q | P | V | Used for |
|---|---|---|---|---|
| `SOLAR_ANALYTICS` | ±4% | ±4% | ±1% (2.3 V) | independent monitoring devices |
| `OEM_INVERTER` | ±4% | ±4% | none | inverter telemetry |
| `NO_TOLERANCE` | 0 | 0 | 0 | the literal standard (Table G.2 checks) |

Tolerances widen the **conformance** bands only. **Curtailment uses no
tolerance.** Other settings: `rating_basis` (`ac_capacity_kw`, or `s_99` as a
sensitivity), `circle_reactive_power` (`measured`, `required`, `both`),
`exclude_export_limited_sites` (`both`, `flex_export_detected`,
`export_limit_kw`, `none`; default both), `volt_var_band_power` (`measured`,
the agreed reading and default; or `expected`: Volt-VAr zone and band read at
what P should be given Volt-Watt), `voltage_offset`
(`none` by default; `scaled_with_current`: measured V + `voltage_offset_at_full_output`
x S / rating, the AS/NZS 4777.1:2024 Cl. 3.3.3 form; `constant`: measured V +
`voltage_offset_constant`). The offset voltage is used for every test and limit
of both modes, the requirement and curtailment (not for the trip flags); the
assessed table keeps the measured `voltage` and adds `assessment_voltage`.

## Running the tests

From the repository root, in the `ciccada` environment:

```
python -m pytest -o addopts= vv_vw_joint/tests
```

The tests check every row of
`bms_sa_review/shared/full_tolerance_binding_requirement_examples.xlsx` (within
the xlsx rounding of 0.05 point), every row of Table G.2 (within its rounding of
0.5 point), and the attribution examples and identities.

## Data notes: inverter rating and panel size

From the Solar Analytics metadata (`meta_up23c`; local copy `ami_site_metadata.parquet`):

- `ac_capacity_kw`: total inverter output capacity on site. This is the default
  **rating** (stands in for rated apparent power S) for the circle, the Volt-Watt
  cap, the cap on available power and the clipping column.
- `dc_capacity_kw`: total solar panel wattage on site (the **array size**, at
  laboratory rating; on a roof panels rarely deliver their full rating).
- `s_99`: 99th percentile of observed apparent power; the rating sensitivity.

Local store, 10,562 sites (checked 17 Dec 2026): both fields are filled for every
site; the median site has 7.0 kW of panels on a 6.0 kW inverter; 79% of sites have
more panel than inverter capacity; panels ÷ inverter is 0.95 / 1.01 / 1.18 / 1.32 /
1.33 at the 10th / 25th / 50th / 75th / 90th percentiles. Oversized sites reach
the inverter rating on sunny middays: that is where clipping happens and where the
Volt-VAr circle can take active power.

Caveats to revisit:
- both fields are recorded values, not measurements;
- `ac_capacity_kw` sometimes holds an active-power rating (kW) where the
  maximum apparent power (kVA) is higher, which makes the circle too small. The
  rating inventory (`bms_sa_review/shared/rating_inventory.py`) found the recorded
  value equal to the datasheet maximum kVA for 43% of sites, a kW-not-kVA model for
  about 1%, an unchecked model for 24% and no model for 32%;
- `s_99` is below `ac_capacity_kw` at about 90% of sites (Jan 2025, median ratio
  0.97), so an `s_99` circle is usually smaller;
- planned: break curtailment down by panels ÷ inverter (notebook 04); a
  model-to-kVA lookup stays a possible opt-in only.

## Outputs

Tables, figures and caches go to `%LOCALAPPDATA%\ciccada\vv_vw_joint\` (override
with `CICCADA_DATA_DIR`), never into the repository. No site IDs or site-level
results are written in this folder.

## Limitations (so far)

- **Fixed voltage.** Every attribution holds the measured voltage fixed. In
  reality Volt-VAr absorption lowers the voltage (so Volt-Watt would bind harder
  without it), and Volt-Watt lowering P also lowers it. Not covered for now.
- **Trip and ramp flags** are heuristics on 5-minute data (switchboard voltage,
  no inverter status); they are reported, never used to filter.
- **Export limits** are not modelled as a fourth limit; export-limited sites are
  excluded instead (setting above). Both site flags are site-level, not
  per interval, and unvalidated (`export_limit_kw` is user-entered;
  `flex_export_detected` is a flat-P heuristic).
- **Rating** is a proxy (`ac_capacity_kw` mixes kW and kVA; `s_99` is empirical).
- **Available power** (GHI estimate) is missing for many high-voltage intervals,
  and its training excludes intervals above 253 V and at the rating.
- **Switchboard voltage** is below the inverter-terminal voltage while exporting
  (AS/NZS 4777.1 allows up to 2% at rated current); a sensitivity setting exists.
- **Response times** (Table 3.5: commence within 1 s, complete within 10 s) are
  not yet accounted for; a planned future addition.

## Whole fleet, 2024-2025 (notebooks 08 and 09)

Fleet: the local store's sites (the AMI-selected sites: 1 or 3 load circuits,
duplicate and inactive circuits dropped, sites with storage or sign problems
excluded), export-limited sites excluded, 1 or 3 PV circuits: 9,453 sites over
the two years on 2,370 BoM grid points. `lib/fleet.py` runs every step in saved
pieces under `cache/fleet_<tag>/` (default tag `2024_2025`) and skips pieces
already saved, so a run that stops resumes where it left off: observations per
chunk x month, fits per chunk (parallel processes), estimates per month x chunk,
the assessment per month x estimate. Files are written under a temporary name
and renamed when complete. The site quality gate is pooled over all months.

## What-if scenarios (notebook 03, section 6)

`lib/scenarios.py` assesses the selected site-day, and optionally the site over
any months, under the notebook's choices (the baseline) and under a scenario
with some choices changed: tolerances, a voltage offset at the inverter
terminals (`scaled_with_current` or `constant`; used for every test and limit
and for curtailment), the estimate (source or scale), the rating, and the
Volt-Watt counting rule (`required_response`, `milestone3_ghi`, `all_exposed`,
`estimate_only`) on a limit (`ours`, `milestone3`). The Milestone #3 rule
is `milestone3_ghi` on `milestone3` with no minimum. Outputs: a side-by-side
table, the joint panel under the scenario, the intervals that changed, and the
site's verdicts and curtailment per month and pooled. Nothing is saved. With the
baseline choices it reproduces the saved month tables.

## New data (a new year)

Upstream first: the local store extended (and its site metadata), the Stage 1
tables built for the new months, BoM partitions present. Then notebook 08 with
the new months added to `MONTHS` and `EXTEND = True` (new sites get new
chunks; saved pieces are kept; existing sites keep their fits unless
`REFIT = True`; the gate is pooled again and every month registered again;
the number of sites whose gate verdict changed is printed). Then notebook 09
with the same `MONTHS` (only new months are assessed; `REASSESS_MONTHS` to
redo earlier ones) and the periods to pool in `POOLING_PERIODS`; then
notebook 10 with the period to break down.

## Breakdowns (notebook 10)

Pooled verdicts (notebook 09) by install period (18 Dec 2021 cut), install
year, manufacturer, DNSP, state, cohort, inverters, DC/AC ratio, AC capacity,
residential size. Manufacturer and DNSP appear only as the codes of the local
key files (`CICCADA_KEY_MAPPING_DIR`: `OEM.csv`, `DNSP.csv`), through the
shared `ami_analysis` mapping functions; values missing from a key file show
as "unmapped", never as names.
