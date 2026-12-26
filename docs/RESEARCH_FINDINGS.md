# RESEARCH FINDINGS

predictive_dataset_v124/audit.csv sums to 8,016 positive 60 s rows across the research period. Overlapping rows can describe one onset. quantile_60s_v12c/metrics.csv reports March raw historical 0.05 quantile coverage 0.00944 on 80,078 balanced rows. This is a separate target. Neither statistic demonstrates tradability.

## March 2026 smoke at 60 seconds
reports/shock_v12d1_15781ee3c5fe44f0b2c83b7470ab7d51/2026-03. Training 77,429 rows (306 positive), February calibration 57,563 (735 positive), March 80,234 scored (973 positive). Export contains 80,235 timestamps including one unknown label and 36 probability columns. Technical_raw Brier 0.011538 vs Volatility_raw 0.011595. Paired difference 95% interval [-0.000738, 0.000634] over 22 days. Technical log loss 0.05947 vs 0.05150 for volatility. No established advantage. Technical caught 36 of 139 eligible onsets among 140 total, median lead 34 s, 60 false episodes. Early 22/129 and strong 27/115 use separate calibration thresholds.

December through March audit shows zero label discrepancies and nesting violations, one missing per horizon. 317 dense starts vs 318 regime starts. March 9 at 01:01:03 UTC was row 61 of segment zero, velocity -2.0299 after null. Only the regime counted that first velocity.

## Full V1.2D.1 walk-forward

Run reports/shock_v12d1_26d41089384d41ca92f74d9856fb53cc. Seven monthly tests March through September 2026, 153 UTC days, 506,270 unique signal timestamps, 506,265 scored at each horizon. All 49 exports passed scripts/summarize_shocks.py checks. March 60 s unprojected probabilities exactly reproduced the smoke run. Source audit across 216 days found 1,287 dense and 1,288 legacy onsets. Three legacy-only first velocities (March 9, June 15, July 27) and two dense-only seconds missing from regime rows (April 8, June 9). No V1.2A.4 label or nesting differences.

Exploratory comparison selected after inspecting results. Brier is observation weighted. Reference is Volatility_raw. Ensemble_raw averages technical HGB, technical logistic and temporal HGB without calendar. Projection corrected 70,278 inconsistent vectors. Paired 95% percentile intervals use 1,000 resamples of UTC days, without multiplicity adjustment or model refitting.

| Seconds | Reference | Ensemble | Projected ensemble |
|---|---:|---:|---:|
|5|0.002070|0.002202|0.001999|
|15|0.004794|0.004318|0.004145|
|30|0.007890|0.006612|0.006547|
|60|0.012777|0.010826|0.010670|
|120|0.018562|0.015918|0.015696|
|300|0.030268|0.025614|0.025502|
|600|0.043603|0.036715|0.036459|

At 60 seconds unprojected ensemble improves Brier in all seven months. Projected difference interval [-0.003093, -0.001308]. Projected ensemble caught 828/1089 eligible onsets out of 1110 total. Episode precision 34.0%, falling to 12.7% under 25 points. Different population thresholds prevent a fixed-rate comparison. Calendar_raw and History_raw unprojected Brier 0.012141 and 0.012823 vs Technical_raw 0.012059. Calendar evidence remains retrospective. No execution or profitability inference.

See summary/checks.csv, scores.csv, comparisons.csv, events.csv and consistency.csv. Monthly AP is averaged equally, monthly ECE by observation count. Regenerate on a complete run without an existing summary folder using .venv/Scripts/python.exe scripts/summarize_shocks.py RUN_DIRECTORY.

## V1.2D.2 robustness

Run reports/shock_v12d2_63ab30e69c114394880e37323ca6710d reuses D.1 out-of-sample forecasts. All seven horizons favor the projected ensemble over raw volatility for all-market Brier with 3, 5 and 10 day blocks, including the sensitivity omitting June test scores. At 60 seconds the five-day paired interval vs volatility is [-0.003059,-0.001207]. Excluding June the Brier scores are 0.007432 vs 0.008447. Against projected isotonic technical logistic (0.007445 without June), the difference interval spans zero [-0.000129,0.000085].

With 60 seconds between alerts, ensemble recall falls from 76.0% to 73.4% and false episodes per estimated hour from 1.29 to 0.88. June accounts for 514 of 799 catches. Without June 285/529 eligible events were caught. Under 25 points recall drops from 46.0% to 32.0%, false rate from 2.11 to 1.42 and precision from 12.7% to 11.4%. Suppression reduces traffic at a recall cost.

Equal monthly counts yield 646 expected distinct catches for ensemble vs 621 for isotonic technical logistic across 939 alerts. Under 25 points isotonic past-volatility logistic leads these two with 273 expected catches vs 262 and 260 across 1208 alerts. Exploratory descriptive results only.

The frozen September candidates reproduce original projected scores with max errors 4.45e-16 or less. All seven serialized bundles passed checksum verification. The walk-forward metrics describe monthly refits, not independent validation of these fixed bundles.

## V1.2D.3 September rehearsal

reports/shock_v12d3_fbc4c2e6f6ea4fdc846c3646bbec71ad contains 22 UTC weekdays, 60,103 reconstructed candidates, 60,067 scored and all 57,859 legacy timestamps. Maximum common-row absolute 60 s probability difference below 4e-15. Prefix checks at one cutoff per day covered 30,069 rows. This checks offline causal reconstruction, not feed receipt times. 2,244 added rows reflect the combined eligibility change, not necessarily execution filtering alone.

Dense exposure 1,803,427 seconds (500.952 hours) vs 381,951 seconds (106.098 hours) using capped legacy signal gaps. The rate changes mechanically. Do not compare the two as evidence of improvement. Ensemble caught 24/33 eligible onsets, 9 correct alerts of 66 scored, 57 false and one unknown. Logistic caught 26/33 with 10 correct alerts of 67, 57 false. One alert can cover multiple distinct onsets. Both below 25% precision. Brier difference +0.00000184, 95% block interval [-0.00006471,0.00007119]. Insufficient eligible events, no independent inference. September previously explored.

## V1.2D.4 causal retraining

Cache reports/causal_v12d4_7b6eb47b85ba4021a976b57848f0536b. Run reports/shock_v12d4_f3be3ece01d849b0b64f86550ecaf079, summary_134e7c412b9c40e8bc83426490caff36. All 216 daily prefix checks passed (334,775 rows). 669,221 candidates include all 641,262 historical signals. Seven monthly tests cover 524,947 timestamps, 524,605 scored at 60 s. Four primary alerts are unscorable. D.4 requires the origin and full follow-up within one dense segment, reducing common 60 s scores to 506,181.

At 60 s projected ensemble Brier 0.010410 vs volatility 0.012455, paired difference 95% interval [-0.002960,-0.001181]. All seven pointwise intervals favor ensemble over volatility. Against isotonic logistic 0.010556 the interval [-0.000375,0.000032] includes zero. Without June ensemble 0.007229 vs logistic 0.007217. On common rows new ensemble 0.010705 vs historical 0.010665, difference interval [-0.000019,0.000108]. No clear ensemble improvement from retraining at any horizon on common rows. September-only direct D.2 comparison on the expanded population gives 0.002036 vs 0.002059 for ensemble and 0.002050 vs 0.002057 for logistic (new vs old).

Primary ensemble caught 810 of 1101 eligible events. 383 of 1198 scored alerts succeeded. 815 false over 3489.07 dense hours. Without June recall drops from 73.57% to 53.90%. For displacement under 25 points the 99/99.5/99.9 calibration percentiles yield precision 10.99/14.15/24.57% and recall 32.38/25.29/12.59%. No change to primary rule.

September contained 18 positives at 5 s, below the calibration floor of 20. Both frozen candidates use the last valid fold (through July, August calibration). Serialized bundles verified at all horizons. September predictions reproduced exactly. This is exploratory evidence, not independent validation.

## V1.2D.5 October 2026 independent validation

Explicit authorization covered October only. Frozen D.4, no fitting or tuning. September rehearsal reproduced 14 forecast series. October was opened once and is now an evaluated period. See reports/shock_v12d5_october/complete.json and daily.csv. All 22 weekday partitions passed, 7,202,800 ticks, 79,768 signal timestamps, 79,716 scored (99.935%), 505.196 dense hours. Of 68 dense onsets, 65 were eligible. The sample misses the required 100 eligible starts.

| 60 s metric | Ensemble | Isotonic logistic |
|---|---:|---:|
| Brier | 0.004533 | 0.004668 |
| Eligible events caught | 46/65 | 49/65 |
| Correct scored alerts | 29/147 | 30/157 |
| Precision | 19.73% | 19.11% |
| False alerts/hour | 0.234 | 0.251 |
| Unscorable alerts | 1 | 1 |

A single alert can cover multiple starts. Paired difference -0.00013539, circular five-day block 95% interval [-0.00035776, 0.00003840]. Statistical outcome inconclusive. Primary alert precision failed the required 25%. No promotion or threshold change. December remains sealed. No execution inference.

## V1.2D.6 event diagnostics

Final run reports/shock_v12d6_01bce95e06434cb39e7d48180f2d42a5. March-September D.4 all-market alerts at 60 s reproduced both original monthly counts. Same-day single-link clustering at 60 s yields 453 episodes from 1110 crossings. Both candidates caught 278/450 eligible first onsets. Ensemble recall 61.78% [50.58%,70.64%], first-onset precision 23.21% [20.98%,24.95%]. Without June 102/249 caught (40.96%). At 30/120/300 s spacing recall was 63.83/60.85/57.45%. Splitting opposite directions at 60 s gives 296/473. These are exploratory definitions.

Ensemble median warning before first crossing 16 s. Of 276 measurable caught first onsets, 197 alerts came at or after the final 25-point run began. Only 41 preceded it with absolute displacement under 25 points (median 36 s to crossing). Two run starts left censored. Among all 278 detections, 216 had both 5 s velocity and acceleration aligned with the eventual crossing direction. This retrospective alignment is not directional prediction.

Of 815 original false alerts, 42 were already active, 306 reached 60 to below 75 points, 346 reached 40 to below 60 and 121 stayed below 40. Peak refers to absolute rolling 60 s displacement, not movement from alert mid. An additional 105 successful alerts only caught later crossings under 60 s grouping.

Overall predicted 1.333% vs observed 1.339%. During 09:30-10:30 New York the forecast was 0.797% vs 1.722% observed across 18,753 rows. In the 80-100% probability bin 207 rows averaged 84.38% vs 65.70% observed. Only 45 alerts at low tick frequency (20% precision) vs 1,153 at high (32.44%). 1,197 of 1,198 alerts in high past volatility. Spread split uses unrounded values, with potential floating-point sensitivity around 1.8 points. Overlap and regime imbalance limit inference.

## V1.2D.7 first onset, pooled March-September 2026

Input reports/first_onsets_30482397600b4e929c4136d2074fcc7f. Run reports/shock_v12d7_288c0cfb60c34d05b2d68a56f18b5b8d, summary_f45c8df134a141b59f8c6565a937f1a1. All 21 folds audited. Original 60 s forecast horizon, three displacement thresholds. New at-risk population excludes active states, insufficient warmup and recent onsets. Of 453 episodes at 75 points, 436 are eligible and 388 have quiet opportunities.

| Target | Motion Brier | Technical Brier | Technical precision below 25 | Recall below 25 |
|---|---:|---:|---:|---:|
|40|0.045592|0.037923|822/1634|822/3262|
|60|0.017508|0.016316|308/1632|308/925|
|75|0.008381|0.009429|105/1503|105/388|

Technical minus Motion paired 95% block intervals on all at-risk signals are [-0.008987,-0.006271], [-0.001807,-0.000588] and [0.000423,0.001874] respectively. Signs persist without June, though the quiet 60-point interval then crosses zero. At 75 points 76 of 300 Technical detections on the all-signal rule precede the final signed 25-point run. The separate quiet rule catches 105. At equal monthly counts quiet expected precision Technical vs Motion is 50.21 vs 34.53%, 18.98 vs 12.18%, 7.33 vs 5.38%. Probability quality and tail precision answer different questions.

The retrospective calendar covers 844 scheduled clusters. At 75 points per-signal prevalence is 0.877% outside event windows, 2.661% imminent and 3.344% release. Overlapping signals are not independent events. CalendarProxy minus Technical Brier is +0.000186 [-0.000180,0.000519]. Proxy also increases Brier at 40 and 60. Conditional recalibration at 75 increases Brier by 0.000238. No promotion. All results exploratory, no new independent validation.

## D.8 early 40-point diagnostics

Run reports/early_v12d8_de998ce8594e4ff2953641d13fa75a8c, summary reports/early_v12d8_de998ce8594e4ff2953641d13fa75a8c/summary_b7046e0e7ac84810afa9d1a451da7b43. Seven monthly tests, 453,087 scored quiet opportunities, 1,635 Technical alerts, 1,634 scored, 822 hits. Lead median 22 seconds (quartiles 11 and 35), final 25-point run lead 15.5 s. Median movement signed by realized crossing from signal 19.185 points, from delayed entry 18.625. In 21 hits the latter was nonpositive. This conditional diagnostic uses future information.

Technical Brier 0.03074 vs ClockRV 0.03150 and MotionClockRV 0.03114. Paired difference vs MotionClockRV -0.00040, 95% block interval [-0.00061,-0.00020]. At 1127 equalized alerts expected precision 51.11% vs 51.71% for MotionClockRV. Monthly Technical precision ranges 36.56% to 67.57%, excluding June 46.94%. Retrospective release window 16/21 hits vs normal 668/1366. Small dependent samples, no live inference.

For 1632 valid independent quote simulations, mean effective latency 276 ms and average bid/ask cost 1.985 points. Average net points per signal including 1 additional point cost for Momentum -3.563, Forward -2.877, Crossing -3.483. All three 95% block intervals below zero. Forward gross +0.108, excluding June -0.035. Crossing classified 82.36% of realized event signs, but only 48.16% of nonzero entry-to-exit mid changes. Crossing mean net +3.195 points conditional on hits vs -10.260 on misses. Outcome partitions are retrospective and cannot gate execution. No portfolio-level return claim.

## V1.2D.9 directional edge

Run reports/directional_v12d9_dcbd11bebf534127859373743c31df4b, summary reports/directional_v12d9_dcbd11bebf534127859373743c31df4b/summary_faac3d8fdaf4499eaf137f9e2db06d92. 1,635 D.8 alerts, 1,632 comparable at all four horizons and all three latencies over 153 research weekdays. D.8 60 s execution outcomes reproduced. Rules in docs/plans/V1.2D.9_DIRECTIONAL_EDGE.md. No October or December 2026 inputs.

| Net points per comparable alert | 5 s | 15 s | 30 s | 60 s |
|---|---:|---:|---:|---:|
| Momentum | -2.960 | -3.366 | -2.898 | -3.563 |
| Reverse | -3.062 | -2.625 | -3.091 | -2.407 |
| Forward | -3.264 | -2.957 | -3.312 | -2.877 |
| Crossing | -2.964 | -3.402 | -2.769 | -3.483 |
| Direct | -2.813 | -2.912 | -3.714 | -3.509 |

All 20 active rule/horizon averages were negative under every delay and without June. All simultaneous upper bounds were negative. The least negative observed result, Reverse 60, had gross +0.578, net -2.407, simultaneous interval [-3.906,-0.909], -2.615 excluding June, -3.407 under slippage stress. Only August was positive. Median mid MFE 16.13 and MAE 15.00, not achievable exits. Even with only observed spread the best base-case average was -1.407. The four archived side paths had negative averages at every second from 1 through 60. These retrospective rankings cannot identify an optimal exit.

None of 28 calibration gates passed. Only 12 positive above-threshold calibration predictions at 60 s across the folds, none at shorter horizons. Four selective rules and the adaptive horizon rule stayed flat, yielding no evidence of positive returns. No promotion.

## V1.2D.10 risk filter

Run reports/risk_v12d10_cf5faba1247e4fac881767df4eb1f1ad, summary reports/risk_v12d10_cf5faba1247e4fac881767df4eb1f1ad/summary_777f68a117ac4e3da08288b10e60c0a5. 453,330 quiet opportunities, 108,527 independent-grid decisions, 107,089 usable 60 s outcomes. 1,438 excluded for quote coverage. The 1,632 valid alert simulations reproduce D.8. Equalized exposure of 101,609 positions per rule across 153 days is a retrospective weighted diagnostic.

Among momentum positions a 20 point adverse quote move occurred after 45.77% of valid alerts vs 7.07% on the unfiltered grid. Mean adverse excursion 22.295 vs 8.742. Spread widened by >=1 point after 51.84% vs 15.55%. But 777 matched alert-control pairs (47.5% of all alerts) yielded 44.53 vs 44.66% stop touches, difference -0.13 percentage point [ -5.46, 4.99 ]. Mean peak spread 3.390 vs 3.498 and tick rate 7.574 vs 7.559 per second. No clear incremental deterioration. Retrospective economic release stratum has only 21 alerts (8 touches), insufficient for a general conclusion.

| Equalized momentum exposure | 20 pt touch % | 40 pt touch % | Worst 5% mean loss | Mean net |
|---|---:|---:|---:|---:|
| Uniform retention | 7.000 | 0.781 | 27.166 | -2.962 |
| Technical | 6.675 | 0.676 | 26.467 | -2.968 |
| ClockRV | 6.723 | 0.678 | 26.488 | -2.965 |
| MotionClockRV | 6.714 | 0.676 | 26.472 | -2.966 |
| Skip NY opening hour | 7.162 | 0.797 | 27.365 | -2.956 |
| Previous-month RV95 | 6.083 | 0.516 | 25.305 | -2.975 |

Technical minus ClockRV 20-point touch rate -0.0487 percentage point (95% block interval -0.0810 to -0.0171). Without June -0.0279 [-0.0577, +0.0031]. Mean net difference -0.0030 points [-0.0115, +0.0055]. The strict joint criterion fails on the mean estimate. RV95 removes 3295 positions natively vs 1025 for Technical. Equalization balances retained time, not the number of targeted exclusions. Native Technical removed 458 winners, missed 9988.45 points and avoided 12196.25 loss points. The resulting reduction in cumulative loss is consistent with less exposure to an already losing baseline. No promotion.

## V1.2D.11 adaptive risk

Run reports/risk_v12d11_c6dfce12db4f4a099530fd0ca1de6c6e, summary reports/risk_v12d11_c6dfce12db4f4a099530fd0ca1de6c6e/summary_31ffc8eb62154856a9a79bf50d5e234b. Seven monthly tests, 108527 timestamps and 107089 valid outcomes. Strict comparison uses 4508 complete blocks of 20, skipping one per block for all models. The 85652 retained opportunities per model exclude entire blocks with missing paths and incomplete end-of-day blocks. 1638 HGB and 1556 RV60 exclusions occurred at the last slot for stop20.

HGB vs RV60 stop20 Brier 0.056925 vs 0.057448, paired difference -0.000524 [-0.000674,-0.000368]. The retained risk was higher for HGB (6817 vs 6789 touches, +0.0327 percentage point [0.0047,0.0617]). Excluding June the difference was +0.0454 percentage point. Net per position -2.956 vs -2.946 and mean worst 5% loss 28.374 vs 28.306. No promotion. Logistic with session, volatility and liquidity features had 6780 touches and Brier 0.056899. Incremental stop20 Brier differences from adding session and liquidity to the preceding logistic model were -0.000156 and -0.000357. Additional motion variables gave no clear gain.

For widening >=1 point, retrospective calendar proxy improved HGB Brier from 0.128131 to 0.124344. Paired difference -0.003787 [-0.005117,-0.002394], still negative without June. Retained widening changed by -0.0023 percentage point [-0.0388,+0.0326]. Among 319 imminent observations the observed rate was 29.15%, HGB forecast 16.65% and calendar proxy forecast 23.13%. Calendar timing is unverified. Gains outside release windows may include time-of-day or seasonal effects. All nonprimary comparisons are exploratory.

## V1.2D.12 economic schedule and liquidity

Runs reports/liquidity_v12d12_cb18e7af3c1845869df95db0fdd940c1 and reports/liquidity_events_v12d12_107815f1936447edb4d128800697af9b. Across 107089 scored D.11 opportunities the enriched clock Brier is 0.125571 vs 0.124664 with retrospective calendar. Paired difference -0.000907, 95% block interval [-0.001875,+0.0000065]. Removing June still includes zero. A post-hoc check excluding July gives +0.000050 across 89002 observations. Shifting the schedule by -60 and +60 minutes gives 0.123899 and 0.123933 respectively. Moving it one and two local weeks gives 0.124985 and 0.126374. Restricting event distances to 15 minutes gives 0.125961. No evidence that true event timing uniquely explains the D.11 gain. Shifts can retain correlated clock and weekly structure.

771/844 event windows complete, including 463 with multiple codes. Mean of one-second peak spreads 1.86 before, 1.93 during and 1.85 after. 173 widened at least one point in first minute. Median capped recovery 8 s, p90 66.2 s, 2 censored. Auction 58/170 and energy 43/134 are associations, with no causal attribution. Only 6/10 payroll windows complete. Removing two overlapping clusters does not alter widened count.

Forecasting the capped duration conditional on widening (143 OOS events), training-mean MAE 25.59 s, pre-spread ridge 28.36 s, family proxy ridge 29.13 s. On 572 valid OOS events, MAE for total widened seconds in first five minutes is 7.00 s for the mean, 5.66 s for pre-spread and 5.78 s for family proxy. Distinguish the two targets. No deployment.

The clock-only artifact reproduces 22/22 September prefix decisions exactly. Median preparation and inference time measured on already selected feature rows 3.76 ms, excluding feed and feature reconstruction.

## D.13 liquidity robustness

Final run reports/robustness_v12d13_4332f43914b24168b13b21e84a4a3c37. Reproduce with .venv\Scripts\python.exe scripts/liquidity_robustness.py. Frozen D.12 Clock includes market and time features. March-September 2026 on 107089 scored signals across 153 UTC days, Brier 0.125571 vs lagged spread logistic 0.129378. Paired difference -0.003807 (95% block interval -0.007400 to -0.000548). Without July -0.006776. Exploratory leave-one-test-month-out without June +0.000169 (-0.002815 to +0.002796). Months omitted from scoring remain in subsequent training and calibration. No stable advantage established.

Mean forecast 15.56% vs 15.55% observed conceals June 20.96% vs 44.63% and July 42.14% vs 16.95%. Session IDs 0 and 1 favor spread, 2 and 3 favor Clock. NY hour 01 delta +0.00918, hour 21 -0.05772. Descriptive slices only. No risk cutoff recommended.

108527 candidates, 561 invalid entries, 60 boundary, 817 stale exits. All prior quotes within one second. Worst-case empirical difference over all binary completions [-0.004385,-0.002548], not a confidence interval. Restricting observed paths to gaps <=2s gives -0.004587 on 79925 rows. This uses future data for diagnostics only.

## D.14 hourly recalibration

Run reports/drift_v12d14_a85a13d44ccb4248ad587bee7744254d. Reproduce with .venv\Scripts\python.exe scripts/liquidity_drift.py. On 107089 scored decisions and 153 UTC days, rolling Clock Brier 0.101350 vs 0.125571 frozen, 0.129378 frozen Spread and 0.105676 rolling Spread. Paired difference vs frozen Clock -0.024221 (95% interval -0.032422 to -0.016218). Against rolling Spread -0.004326 (-0.005648 to -0.003009), excluding June -0.002638 (-0.003706 to -0.001482). Better point estimates than frozen Clock in six months except April, and than rolling Spread in six except March. All four pooled session estimates favor rolling Clock. First-half monthly replay with unmatured labels removed reproduced both adaptive scores exactly on 54262 rows.

June to July median prior spread 1.80 both months, p90 2.00 to 1.87, median ticks/s 4.15 to 4.22 and median past RV60 8.88 to 9.02. Widening fell from 44.63% to 16.95%, including away from scheduled events (44.84% to 16.75%) and near them (42.19% to 19.00%). Rolling forecasts 40.76% and 18.92%. Neither broker changes nor economic causes established. Eligible sample only. Historical schedules are descriptive proxies.

## D.15 delayed feedback and interruptions

Final run reports/stress_v12d15_216327b9a8e744878c0142dedd9e77fa. Reproduce with .venv\Scripts\python.exe scripts/liquidity_stress.py. Exact D.14 nominal replay on 108527 candidates. All nine scenario and baseline series matched on a truncated 12000-row replay after masking pending outcomes. On 106981 shared valid signals nominal Brier 0.101281 vs continuous prevalence 0.111684, delta -0.010403 (95% interval -0.014114 to -0.007636). Without June -0.005997 (-0.007279 to -0.004716).

Nominal all valid 0.101350. Delays 5 min, 1 h, 6 h, 24 h raise loss by 0.000034, 0.000394, 0.001604, 0.004459 respectively. Suspended updates +0.000090. Feed interruption suppresses 3299 candidates (3263 valid), matched delta +0.000054. Recovery n=3362 delta +0.000189 (-0.000107 to +0.000489). Simulated missing inputs, not a reconstruction of live feature recovery.

Cold rows n=768, forecast 14.12% vs observed 16.41%. Highest two bands show overconfidence. 80-90% n=667 on 37 days, mean 84.49% vs 76.16%. 90-100% n=384 on 21 days, mean 93.10% vs 78.39%. Descriptive only. No operational thresholds.

## D.16 adaptive slope rejected

Run reports/slope_v12d16_eb80cfe963084b7e8cd30ba33bbfe09e. Reproduce with .venv\Scripts\python.exe scripts/liquidity_slope.py. Fixed nominal >=80% cohort, 1051 rows on 40 days, 975 in June. Nominal forecast minus rate +10.66 percentage points (95% block interval +2.48 to +21.88). June +11.46 points on 19 days. Without June +0.48 points on 76 rows. Session IDs 0/1/2/3 gaps +14.64/+10.74/+8.60/+9.73 points on 230/33/161/627 rows. Sparse month/session intervals are descriptive and may degenerate with a single day.

Slope minus nominal Brier -0.006301 (-0.018464 to +0.003291) on fixed high cohort, +0.005644 without June. Overall +0.000385 (-0.000150 to +0.001046), below 20% -0.000042. On slope's own >=80% set (794 rows), 86.49% predicted vs 74.18% observed. Cold forecasts identical on 768 rows. Recovery delta -0.000613 (-0.002110 to +0.000712). Retain D.14 offline. Truncated monthly replays matched both paths on 54262 rows.

## D.17 offline score replay

Run reports/shadow_v12d17_67339e68c9a54383a59611743d1cd903. Exact match on 108527 candidates per path, including 3299 simulated abstentions. Nominal 107089 scored Brier 0.101350. Feed 105228 emitted, 103826 scored retrospectively Brier 0.100857, 103816 usable feedback events. Ten outcomes crossing outage are retained only for retrospective D.15 parity. Different support precludes comparing these raw scores as a gain. SQLite integrity_check ok on both logs. Each path used 22 transactions with close/reopen between batches. Synthetic failure mid-batch and restart matched uninterrupted journal. Nominal >=80% on 1051 valid rows across 40 UTC days, 712 on five busiest days. Distinct days need not be statistically independent. No live or tick-level validation.

## D.18 September 2026 tick replay

Run reports/ticks_v12d18_6c34f309425a468d93d116cac39579fd. 5792432 ticks on 22 days, seven gaps >30s. All 14492 timestamps and final probabilities matched D.15. 14266 valid outcomes, Brier 0.0405718665, 226 unavailable. Rebuilt 21 market/time inputs within 1e-12 of transformed archive plus seven time fields from timestamps. All 6094 noon-prefix candidates selected by the eligible grid matched full-day rows. Run reports/restart_v12d18_e674737731f7489085fa0e5feb517092 reproduced 657 decisions after process replacement on Sep 1. In a separate injected 60s gap diagnostic that day, next eligible signal 285s after gap end, including event wait.

24.41s internal wall time, 710.72 MiB Windows process peak working set. Single eligible row preparation and scoring median 5.47ms, p95 7.48ms across 22 samples. No tick reconstruction or ingestion in this latency. Historical replay only, September already explored.

## D.19 bounded tick stream

Run reports/stream_v12d19_e8dda0115c5742b9a7c10be12173696d. Both 4096 and 8192 tick batches processed 5792432 ordered September ticks, detected seven gaps and exactly reproduced all 14492 D.18 signals, forecasts and truth including 226 missing. Raw Clock also matched D.15. Both output tables identical including end times. Restart after 102400 ticks in a fresh process. Peak working set 351.11 MiB during resumed invocation, maximum retained quotes 7944. Compute median/p95 ms per chunk 11.62/14.74 and 14.33/17.87. Median chunk spans 1122.75 and 2283.01 market seconds. These timings exclude acquisition, queuing and SQLite writes.

Run reports/cadence_v12d19_c68d27fe40b844f5ac04a874e23a3625. Sep 1 14:00 UTC ten minutes, 587 nonempty seconds, 8/8 matured forecasts matched. Compute median 9.79 ms, p95 13.49 ms, max 18.96 ms. Small offline diagnostic only. Initial run stopped on all-null warmup inputs. Typed NumPy conversion fixed this before both complete runs.

## D.20 independent clock

The first run failed on pending feedback at midnight. The carry-over replay reports/clock_v12d20_94fc112a05f44e6c90fde091bee151d0 finished every selected second but the old finalizer required an empty queue. The corrected finalizer audited both existing journals read-only in reports/clock_audit_v12d20_d2ae834d78324e3fad3fc836d7f7c715. Reproduce with scripts/liquidity_clock.py --audit reports/clock_v12d20_94fc112a05f44e6c90fde091bee151d0. Exact 14492/14492 predictions per mode, SQLite integrity and all receipts through Sep 30 23:59:59 UTC checked. Nominal 14266 scored Brier 0.040572, one pending expiry. Five-minute delay 14264 scored Brier 0.040579, one pending expiry and two delayed. Different support. Each path counted 1900778 heartbeats, 275833 empty seconds and eight silence alarms. September 7 ended with about four hours without quotes, explaining the extra alarm beyond seven internal gaps. No cause inferred.

reports/clock_smoke_v12d20_1e0300d2a62b4201a9091fd360256e32. Sep 1 14:00 UTC, 600 beats including 13 empty seconds, nine exact publications. In-memory tick processing through SQLite commit median 18.92 ms, p95 26.29 ms, maximum 28.14 ms among nine publications. reports/clock_restart_v12d20_628d3fa216804073a9e2cafb8e403af8 restored the pending forecast on a copy, accepted its result once and rejected repeat delivery.

## D.21 unified recovery

Use reports/recovery_v12d21_6980974621e94bcda175aef3de71ac5a. Supersedes reports/recovery_v12d21_51ae8363279048389c40261eb470936e, where recovery suppression started up to one transaction too early. The corrected replay keeps the 14:00:08 UTC signal and invalidates its outcome spanning the 14:00:20 loss. All prior publications match normal. September 5792432 ticks, 2112 commits, 14492 publications and 14489 feedback records identical to D.20 delay5, 14264 scored and three pending. Two-day drill 540333 input ticks, 5314 removed, three candidates suppressed during feature recovery. First new publication 1074 s after scheduled return. 1320 published, 1319 feedback, one pending, 1297 scored. Five forced exits restored cursors 54, 55, 56, 57, 96. Exact final journal, audit, schedule and state match vs uninterrupted outage control. SQLite integrity passed. Process interruption only. No power-loss test.

## D.22 durable publication

reports/durable_v12d22_953ae2d253de4a2cb3df53b1e653852a. All 14492 signals and 14489 feedback records exactly matched D.21 after independent tick outcome construction. 14264 scored Brier 0.040578947, 225 invalid, one path still open and two mature results awaiting receipt. SQLite integrity passed. September elapsed 178.04 s, process CPU 142.27 s, peak working set 336.98 MiB. Publication transaction median 2.67 ms and p95 6.47 ms excluding feature generation.

reports/durable_smoke_v12d22_fc42800a4162448689c40fdfb253f553. Eight one-second adapter publications in ten minutes. Median 27.25 ms, p95 29.72 ms, median commit stage 7.85 ms. One state restore 4.76 ms excluding process and model loading. Forced exits before and after the first publication commit gave the expected visibility. Independent reader confirmed forecasts before feedback. Signals, feedback, committed packet IDs, checkpoint and clock state matched uninterrupted replay. No new predictive validation.

## D.23 regular session

reports/session_v12d23_91ca6fbf3e444c33a9b7509c39222757 and reports/monitor_v12d23_ff08f10a83bb4e2b9fe921eeadac75d8. September 1, 2026 regular US cash window after prefix warmup. 104412 historical ticks, 23400 seconds, 595 empty, 242 publications. All session signals and feedback equal D.21. Processing median 11.05 ms, p95 15.41 ms, max 423.91 ms. Publication median 27.03 ms and p95 35.57 ms. No modeled 1 Hz overruns. Restore 5.47 ms with model resident, checkpoint and reopen drill 14.78 ms. Wall 261.42 s, CPU 526.13 s, peak 351.20 MiB, minute samples 129.72 to 335.63 MiB. Maximum retained ticks 7788.

reports/delivery_v12d23_a7390bce985a4496a1b6936844865c97. Thirteen 3s delays, 24 additional held packets, peak two in reorder buffer. Journals unchanged. Separate simulated service queue peaked at three previous seconds and 25 ticks including outstanding delivery. Of 242 publications, 54 fell within 15 minutes either side of four scheduled clusters. Descriptive only. Eight September silences over 30 s include a terminal Sep 7 silence of 14400.418 s. US cash holiday confirmed, CFD schedule unverified. Keep all eight unclassified at instrument level.

## D.24 feed availability

Final reports reports/availability_v12d24_7ef86b495564486ea10bd419f796e7a5 and reports/transport_v12d24_4c44ba26da5d441fbc2cf82031f06988. Both day runs matched D.19 raw signals exactly before suppression. Sep 4 retained 516 of 526, withholding ten during rebuild. Sep 7 retained all 339. Incremental windows cover 18599 seconds, 18 raw candidates, eight published. These windows overlap the day runs. All five SQLite journals passed integrity_check. Six September silences in the two days, three each, none starting within 15 minutes of the local scheduled clusters. The Sep 7 terminal interval is right censored. No instrument-specific closure confirmed. No calibration or economic benefit inferred.

The separate transport drill removes 90 packets including 234 ticks from Sep 4, reopens SQLite during the loss and rejects one late packet. No candidate during the 1020-second rebuild. First publication 1052 s after simulated return. Superseded attempts showed premature clearing of silence state and an invalid test requirement that at least one candidate must occur during warmup. The corrected test checks the actual recovery boundary. Short all-null candidate columns now retain numeric dtype in validate_shocks.py.

## D.25 persistent delivery

Run reports/receiver_v12d25_e97302e2166f4a33b6143e6aa3266da8. Sep 1 simulated delivery 13:43:00 through 14:09:10 UTC. 1571 inputs, 1570 released seconds, 90 missing, 1 expired arrival rejected, peak waiting 3. Six child process interruptions. Two buffered packets survived the first restart. Nine SQLite tables including final state matched control. Seven publications, two unavailable outcomes and five pending. One D.7 PMI observation recorded during missing delivery. First new signal 1060 seconds after the simulated return. No claim of predictive accuracy from this drill.

Continuation reports/settle_v12d25_53e50dbdc07045c1981de27e55090f70 resumed both copies for 370 seconds. All five previously pending outcomes matched tick path reconstruction and were negative. Both journals and state remained identical. Initial continuation attempt stopped on a NumPy module reference in the verification helper. Fixed before rerunning from the original snapshots.

## D.26

reports/macro_v12d26_2a4b19691bf2437d82af1980785e0617. WinError 10013 prevented all five live fetches. Integrity check ok, zero prospective snapshots. reports/macro_smoke_v12d26_9df1291ecdb64f3c9db20c5893f5ae7d. Isolated manual BEA/BLS examples, Jan 7, 8 and 13 2027 at 13:30 UTC. Three synthetic captures produced two revisions, including one schedule change. Initial smoke used a 24h horizon insufficient for the example and was corrected to 48h. No predictive finding or verified live coverage.
