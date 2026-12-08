# Conformance methods: Volt-VAr and Volt-Watt

How every analysis in this repository judges inverter conformance with the
AS/NZS 4777.2:2020 Volt-VAr and Volt-Watt responses (Australia A settings), and
how it summarises the result per site. The same rules apply to the Solar
Analytics circuit data (`bms_sa_review`), the OEM telemetry (`oem_analysis`) and
the standard plots (`standard_plots`). They are implemented once, in
`bms_sa_review/shared/` (`ciccada_config.py`, `as4777_curves.py`,
`vvar_metrics.py`, `vvar_sql.py`), and every pipeline calls those functions.

Rules as of 8 December 2026.

## 1. Data conventions

- Five-minute intervals. Months and days are Australian Eastern Standard Time
  (UTC+10, no daylight saving). Day and night are both included.
- **Valid interval:** voltage, active power, reactive power and the rating are
  all present, the rating is positive, and 0 < V < 300 V.
- **Voltage:** the mean over the site's circuits or phases.
- **Rating** (stands in for rated apparent power S): the recorded AC capacity
  (Solar Analytics) or the 99th percentile of observed apparent power (OEM
  telemetry). Neither is a verified nameplate rating.
- **Sign convention:** generator convention, +Q = supplying, −Q = absorbing.
  For the OEM telemetry the analysis multiplies the stored Q by a per-phase-type
  convention (`oem_analysis/config/se_config.py`: `SINGLE_PHASE_CONVENTION`,
  `THREE_PHASE_CONVENTION`), because single-phase sites report Q with the
  opposite sign to three-phase sites.

## 2. Tolerances

All three apply together, to both responses:

| Quantity | Tolerance | Applied as |
|---|---|---|
| Reactive power Q | ±4% of the rating | band widened by ±4% |
| Active power P | ±4% of the rating | capability read at P − 4% |
| Voltage V | ±1% of 230 V = ±2.3 V | curve evaluated over V ± 2.3 V |

The Q tolerance follows the project's reading of the standard. The P and V
tolerances are an extension adopted in this project to allow for measurement
error; they are configurable (`ciccada_config.CONFORMANCE`).

## 3. Volt-VAr

### 3.1 Accepted band

At each interval the accepted reactive power lies between two edges:

- **lower edge** = the smaller of (a) the smallest curve response over
  V ± 2.3 V and (b) the minimum reactive capability at P − 4% (Figure 2.1),
  minus 4% of the rating;
- **upper edge** = the largest curve response over V ± 2.3 V, plus 4% of the
  rating.

### 3.2 Zones

| Zone | Power | Voltage | Meaning |
|---|---|---|---|
| A | sufficient | the whole band excludes zero | a response is required |
| B | sufficient | otherwise | no response required |
| C | low | measured V outside 220–240 V | low power, voltage outside the deadband |
| D | low | measured V inside 220–240 V | low power, voltage deadband |

- **Sufficient power:** |P| − 4% of the rating ≥ 20% of the rating, i.e.
  |P| ≥ 24% of the rating.
- With all tolerances, the band excludes zero above 243.5 V and below 216.5 V
  (241.2 V / 218.8 V with the Q tolerance only).

### 3.3 Categories

r = measured Q ÷ the nearer band edge (signed).

| Category | Rule |
|---|---|
| Pass | inside the band |
| Adverse | r < −0.1 (wrong direction) |
| Inactive | −0.1 ≤ r ≤ 0.1 |
| Significant shortfall | 0.1 < r < 0.9 |
| Near conformant | r ≥ 0.9, still outside the band |
| Over-response | beyond the upper edge |
| Voltage deadband violation | outside 0 ± 4% where no response is required |

### 3.4 Failure sets

- `reduced` = adverse + inactive + significant shortfall.
- `strict` = reduced + voltage deadband violation + over-response.
- `literal` = strict + near conformant.

## 4. Volt-Watt

- **Ceiling** = the curve evaluated at V − 2.3 V, plus 4% of the rating.
- **Exposed** interval: the ceiling is below 100% of the rating (V > 255.65 V
  with all tolerances).
- **Failure:** measured P above the ceiling in an exposed interval.
- **Estimate of available power:** the Stage 1 counterfactual built from
  global horizontal irradiance (GHI), i.e. what the site would have generated
  without curtailment. It is missing for many intervals.
- **Response required:** an exposed interval where the estimate is above the
  ceiling.

## 5. Headline metrics

Every analysis reports the same two metrics for each response.

| Metric | Volt-VAr | Volt-Watt |
|---|---|---|
| **Required response rate** | failures (`reduced`) ÷ (zone A + failing zone C) | failures ÷ (response required + failures with the estimate below the ceiling or missing) |
| Not assessable below | 10 zone A intervals and 1 day | 10 response-required intervals |
| **Non-conformance frequency** | failures (`strict`, any zone) ÷ every valid interval | failures ÷ every valid interval (any voltage) |
| Not assessable below | 288 valid intervals (one day) | 288 valid intervals |

- **Site verdict:** conformant if the failure share is at or below 10%;
  otherwise non-conformant; or not assessable. A not-assessable site is never
  counted as conformant.
- **Reading the two together:** the required response rate asks whether the
  inverter responds when a response is needed; the frequency asks how often it
  is out of conformance over all of its operation. The required response rate
  is the stricter of the two, because the frequency's denominator also contains
  intervals where passing requires no action.
- **Volt-Watt failure split:** *confirmed* failures (the estimate is also above
  the ceiling) and *measured-only* failures (estimate below the ceiling or
  missing). An exposed interval with no estimate and P at or below the ceiling
  is unknown; it is not counted as a pass.
- **OEM telemetry** stops when the inverter sleeps, so night intervals are
  mostly missing and its frequency reads higher than for Solar Analytics data.

### Comparison metrics (labelled as such wherever shown)

- **Milestone #3:** the method behind the published Milestone #3 results; its
  tables are kept unchanged.
- **Legacy Volt-VAr rate:** the previous project headline (|P| ≥ 20% at any
  voltage, Q tolerance only).
- **Volt-Watt maximum-output rate:** failures ÷ exposed intervals, with no test
  of whether a response was required.

## 6. Curtailment

Curtailment is a physical estimate on measured values and is reported
separately from conformance.

- **Volt-Watt:** every interval with measured V above 253 V; the limit is the
  curve at the measured voltage plus 4%; curtailed power = estimate − P where
  the estimate is above the limit and P is at or below it.
- **Volt-VAr:** the apparent-power-limit symptom method, unchanged.

## 7. Configuration

| Setting | Where | Value |
|---|---|---|
| Tolerances | `ciccada_config.CONFORMANCE` (`TOL_DEFAULT`, `P_TOL_DEFAULT`, `V_TOL_DEFAULT`) | 0.04, 0.04, 0.01 |
| Zone rule | `ZONE_RULE` | `"band"` |
| Failure set for the required response rate | `FAILURE_DEFINITION_DEFAULT` | `"reduced"` |
| Failure set for the frequency | `FREQUENCY_FAILURE_DEFINITION` | `"strict"` |
| Minimums | `MIN_ZONE_A_INTERVALS`, `MIN_ZONE_A_DAYS`, `VW_MIN_RESPONSE_REQUIRED_INTERVALS`, `FREQUENCY_MIN_VALID_INTERVALS` | 10, 1, 10, 288 |
| Site threshold | `REQUIRED_RESPONSE_THRESHOLD`, `FREQUENCY_THRESHOLD` | 0.10 |
| OEM reactive sign | `oem_analysis/config/se_config.py` | single-phase −1.0, three-phase +1.0 |

## 8. Known limitations

- Ratings are proxies (recorded capacity or observed apparent power), not
  verified nameplates; the curve and every tolerance scale with them.
- Evaluating the Volt-Watt curve at V − 2.3 V raises the ceiling by up to
  about 26% of the rating on the 253–260 V ramp, which makes the Volt-Watt test
  lenient.
- The Volt-Watt required response rate depends on the GHI estimate, which is
  missing for most exposed intervals and only marginally above the ceiling for
  many others.
- The OEM reactive-power sign is resolved per phase type, not per site.
