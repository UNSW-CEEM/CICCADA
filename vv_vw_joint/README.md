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
| 3 | Curtailment for one month (one bounded estimate pull, asked first); notebook 04 | built; the pull has not run yet |
| 4 | Sites conformant to one mode only (both directions); notebook 05 | planned |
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
    joint_state.py       per-interval state of each mode, cross-mode effects, flags
    summaries.py         site results (conformance frequency, required response rate), site-day table
    pipeline.py          month runs in chunks of sites (with or without the estimate); several months
                         combined into one verdict per site (pooled_site_results); parity check
    curtailment.py       curtailment energy per site and site-day; fleet tables by method, balance, group
    explorer.py          site-days by case, the day table (xlsx), the day's curtailment, site metadata
    plots.py             limits against voltage, 3-D operating surface, site-day joint panel
  notebooks/             orchestrators only (outputs stripped)
    01_joint_requirement_walkthrough.ipynb   rules, no data
    02_local_month_conformance.ipynb         one month, local store (fleet results, parity check)
    03_site_day_explorer.ipynb               group -> site -> day: every timestamp
    04_month_curtailment.ipynb               estimate pull (asked first), curtailment by method, balance, groups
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
| Volt-Watt, Milestone #3 (comparison only) | `not_in_scope` (V at or below 253 V), `left_out` (estimate at or below the limit), `pass`, `failure`; limit = Volt-Watt curve at the measured V + 4% of the rating; Hossein's GHI table rule |
| Volt-Watt, required response rate with Milestone #3 tolerances (comparison) | our counting rule (failures / (failures + B1), at least 10 intervals with the estimate above the limit) on Hossein's limit; cells A1–B3 per interval in `volt_watt_milestone3_cell` |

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
what P should be given Volt-Watt), `apply_terminal_voltage_rise`
(AS/NZS 4777.1:2024 Cl. 3.3.3 sensitivity, off).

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
