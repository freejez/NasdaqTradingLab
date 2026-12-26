# RESEARCH PROTOCOL

Use December 2025 onward, expanding monthly training, previous month calibration and March through September 2026 tests. Purge label ends at each boundary. Never impute unknown outcomes. Fit transforms on training only. Compare against prevalence and conditional rates. Use paired days for uncertainty. Reserve October and December 2026. No execution simulation here. See README-predictive.md for distinct execution costs and label timing.

## Shock conventions
A shock begins when absolute completed mid displacement reaches 75 points over 60 seconds after an inactive second. Require 61 warmup seconds. Count new starts in (t,t+h] even during an existing movement. Missing future grids remain unknown. Exact backward ASOF tolerance is zero. Compare absolute velocity_60 times 60 below 40 and 25 points separately. Ongoing starts at 75. Session uses UTC hour, volatility uses training deciles, both shrink with 20 prior observations. Logistic fits median imputation and scaling on training. HGB uses native missing values. Ensemble averages Temporal, Technical and LogTechnical. No class weighting. Skip Platt and isotonic below 20 examples of either calibration class. Equal-weight least squares isotonic projection across horizons requires a complete method set.

PR area is non-interpolated average precision (ap). ECE uses ten equal-width bins. Skill uses historical training prevalence. uncertainty.csv compares Brier using 1,000 paired UTC-day resamples and percentile 95% limits. Alerts exceed calibration quantiles 99% or 95% per subset, so ties can yield zero alerts and realized budgets vary. Merge primary alerts separated by at most 10 s. Duration spans first to last alert. Episode success requires an actual alert covering an onset. Lead uses earliest covering alert per distinct onset. Observed exposure approximates time by summing eligible signal gaps capped at 10 seconds. Economic windows prioritize release through 60 s after, imminent within 60 s before, pre within 900 s before, post through 300 s after, recovery through 900 s after, otherwise normal. Calendar and History are retrospective.

## D.2 replay

Run .venv/Scripts/python.exe scripts/shock_robustness.py then .venv/Scripts/python.exe scripts/freeze_shocks.py RUN_DIRECTORY on its new output. Use only trusted local joblib files. Freeze uses December through July training, August calibration and September reproduction. See frozen/manifest.json for features, checksums, cutoffs and rules. Primary is the projected ensemble at 60 s with 60 s spacing. Compare projected isotonic technical logistic. Keep early populations exploratory.

paired.csv contains 2,000 paired circular moving-block draws per comparison within UTC test months, weighted by observation counts. Excluding June removes June test contributions only, retaining historical training and calibration. Intervals are pointwise. monthly.csv and events.csv use original monthly calibration thresholds and greedy spacing since last accepted alert on scored signals. Exposure remains approximate. For matched.csv, after 60 s spacing, forecast windows are disjoint. Uniform thinning to each month's minimum model count therefore gives expected catches and false alerts by multiplying by the retained fraction. This comparison uses realized counts retrospectively and cannot serve as a live threshold. No thresholds fitted on test outcomes.

D.3 criteria are in plans/V1.2D.3_INDEPENDENT_VALIDATION.md. The rehearsal is locked to September 2026. Run .venv/Scripts/python.exe scripts/validate_shocks.py. Each daily parquet includes timestamps, probabilities, alerts and retrospective 60 s outcomes. Missing labels never remove prior alerts from cooldown. The independent protocol requires separate approval before implementing any reserved-period run.

## V1.2D.4 reproduction

Read plans/V1.2D.4_CAUSAL_RETRAINING.md. From the project root using PowerShell:

```powershell
.venv\Scripts\python.exe scripts/build_causal_shocks.py
.venv\Scripts\python.exe scripts/train_causal_shocks.py <cache-directory>
.venv\Scripts\python.exe scripts/summarize_causal_shocks.py <training-directory>
```

Replace angle-bracket arguments with the paths printed by the preceding command. Build and training support --resume with their respective output directory. The cache keeps a legacy flag for audit only. All fitted columns come from train_shocks.GROUPS. D.4 uses the ensemble and logistic specifications in freeze_shocks.fit. Labels require a fully observable forward grid in the same segment. Scoring excludes labels ending exactly on the next month boundary. Censored alerts still consume the 60 s cooldown. Exposure counts dense seconds with 60 s same-segment follow-up. The fitted calibration month and the monthly test month are separate. The frozen model is refit on the research period through August and calibrated in September. Never interpret September walk-forward predictions as tests of that final refit.

Summary paired.csv uses paired daily Brier differences weighted by observation counts. common_only compares each model with its historical version over identical timestamps with finite labels. Other rows compare the new ensemble to concurrent controls. Negative differences favor the model column. The bootstrap preserves the number of days in each month and circularly resamples five-day blocks. No June refers to scoring only. Multiple threshold comparisons are exploratory. Each population uses its own calibration scores.

D.4 fallback deviation recorded after the walk-forward. If all seven checkpoints exist but final September calibration raises insufficient calibration events, run .venv/Scripts/python.exe scripts/freeze_causal_fallback.py <training-directory> before summarization. This verifies the training code and committed files, checks class counts, refits the last admissible fold and verifies September forecasts. Do not change minimum counts. The actual manifest overrides planned training dates. The D.3 rehearsal script remains pinned to D.2.

D.5 applied docs/plans/V1.2D.5_OCTOBER_VALIDATION.md with explicit October-only approval. scripts/independent_shocks.py checks the D.4 manifest, seven bundle digests and rehearsal compatibility. The completed run is locked. Inspect archived results without rerunning the holdout. Preserve October as evaluated and December as sealed. A new candidate requires new independent evidence.

D.6 runs via .venv/Scripts/python.exe scripts/diagnose_shocks.py. See plans/V1.2D.6_SHOCK_DIAGNOSTICS.md. events.csv stores first-onset flag, leads and 5 s speed and acceleration multiplied by the realized onset sign. Never feed these retrospective columns into predictors. alerts.csv uses original outcomes and first-onset hits. summary.csv includes intervals, clusters.csv supplies daily counts, regimes.csv and reliability.csv cover conditional calibration. Ratios use pooled counts. first_precision requires a first onset in the forecast window. False-alert categories refer to the original target.

D.7 plan in plans/V1.2D.7_FIRST_ONSET.md. scripts/build_first_onsets.py builds an immutable input run. scripts/train_first_onsets.py pins the verified input run and accepts --resume PATH. scripts/summarize_first_onsets.py RUN audits outputs. Motion is logistic using absolute displacement, absolute 5 s velocity and acceleration plus signed 60 s velocity, 5 s velocity and acceleration. Conditional multiplies Technical by (20 + positives)/(20 + predicted sum) within prior calibration session and training-median RV groups and clips to [0,1]. Zone precedence is release through +60 s, imminent within 60 s before, pre within 900 s before, post through +900 s, otherwise normal. Strict calibration percentiles are separate by population. Matched precision is descriptive uniform thinning to each month's minimum count. The signed 25-point run is retrospective only.

D.8 uses docs/plans/V1.2D.8_EARLY_MOVEMENT.md. Run .venv/Scripts/python.exe scripts/early_movement.py then .venv/Scripts/python.exe scripts/summarize_early_movement.py RUN_DIRECTORY. The D.7 alert threshold is never refit. Entry accuracy uses nonzero mid movement from delayed entry to fixed exit. Signal accuracy uses the completed mid at t and t+60s. Event accuracy is conditional on a true first crossing. Reported net costs include quote spread plus one point total assumed friction. Available excursions in alerts.parquet are mid-based diagnostics. No risk capital, financing, margin path, order queues or FX conversion simulated.

D.9 reproduction in PowerShell from the project root. Run .venv/Scripts/python.exe scripts/directional_edge.py then .venv/Scripts/python.exe scripts/summarize_directional_edge.py RUN_DIRECTORY. The first command creates a new run, the second checks hashes and quote accounting then creates a unique summary. See docs/plans/V1.2D.9_DIRECTIONAL_EDGE.md. In policies.csv low/high are family-adjusted bounds on net per comparable alert, diff_low/diff_high are unadjusted descriptive differences from momentum. Zero-trade rows have undefined per-trade statistics. The day, month and zone tables are descriptive. No use of future hits for strategy eligibility.

D.10 plan docs/plans/V1.2D.10_RISK_FILTER.md. Run .venv/Scripts/python.exe scripts/risk_filter.py then .venv/Scripts/python.exe scripts/summarize_risk_filter.py RUN_DIRECTORY. The run writes paths.parquet. Summary filters.csv contains both native exclusion counts and standardized risk, matched.csv covers prior controls, contrasts.csv contains paired differences, groups.csv contains raw economic and monthly strata, daily_weighted_sums.csv contains numerators and exposure weights. Exposure adjustment is for evaluation only. Stop touches are executable quote distances before extra costs. No hypothetical stop fills or intraday margin inference.

D.11 follows plans/V1.2D.11_ADAPTIVE_RISK.md. Run .venv/Scripts/python.exe scripts/adaptive_risk.py and .venv/Scripts/python.exe scripts/summarize_adaptive_risk.py RUN_DIRECTORY. Monthly checkpoints record hashes and timing. RV60 and EWMA use logistic probabilities plus raw volatility ranking. Other scores use calibrated probabilities. Random rows use training prevalence for scoring and one uniform veto per block. Daily sums retain Brier numerators and retained adverse counts. Risk comparisons require fully observed consecutive blocks. Partial_risk includes all valid retained cases from full-length blocks even if another outcome is missing. Session and volatility subgroups describe realized composition, without exact budgets inside subgroups.

D.12: scripts/calendar_liquidity.py runs the monthly ablation and exports the last clock-only HGB plus August Platt mapping. scripts/liquidity_events.py computes event windows and expanding ridge forecasts through the preceding month. Paired MAE intervals resample complete event days 10000 times, seed 42. scripts/liquidity_indicator.py verifies a pinned September artifact and scores one prefix per day. For local feature integration use load() once and risk(bundle,row) on one eligible, strictly historical D.4 feature row. Upstream must enforce D.7 risk40, quiet displacement below 25, D.10 62 s cadence and UTC availability. Output is a probability of spread widening by at least 1 point, not a trade decision. No live connector. See plans/V1.2D.12_ECONOMIC_LIQUIDITY.md.

## D.13

See docs/plans/V1.2D.13_LIQUIDITY_ROBUSTNESS.md. Use paired.csv for primary and sensitivity comparisons. The full leave-one-month-out sweep beyond July was added after inspecting monthly errors. In groups.csv valid_forecast uses scored rows, forecast includes exclusions. Decile IDs represent fixed 10 percentage point bins. Missing label bounds sum rowwise minima and maxima of paired squared loss differences over both possible labels, holding all predictions fixed.

## D.14

See docs/plans/V1.2D.14_DRIFT.md. Hourly intercept solves sum(sigmoid(logit(p)+b)-y)+10b=0 on matured rows. No threshold selection. hourly.csv stores intercepts and recent minus previous window mean changes on matured samples within month. regimes.csv includes all eligible signals. daily.csv contains loss sums. Paired intervals condition on the replayed forecasts and omit uncertainty from model selection. Prior test outcomes become available only after end60, assuming immediate processing. Excluding June removes evaluation rows only. Historical months already explored.

## D.15

See docs/plans/V1.2D.15_STRESS.md. The primary rolling frequency uses prior signals within 120 elapsed hours, end60 strictly earlier than the UTC hour and at least 100 valid observations. Reset restricts to current month. Each comparison uses shared valid rows. Missing forecasts count against coverage. Intervals condition on realized score paths. No-June excludes scoring rows only. Band and session results are descriptive. Cold means fewer than 100 available monthly labels. First24 starts at each month's first signal.

## D.16

See docs/plans/V1.2D.16_SLOPE.md. paired.csv uses fixed D.15 nominal groups, except feed and recovery use the corresponding D.15 outage comparator. bands.csv uses each model's own selection, delta forecast minus observed. Empty groups omitted. Draws counts exclude replicates without support. Subsets are exploratory. daily.csv contains paired loss sums and counts. hourly.csv includes the last matured outcome time and fitted parameters. No-June omits evaluation rows only.

## D.17

See docs/plans/V1.2D.17_SHADOW.md. Run .venv\Scripts\python.exe scripts/liquidity_shadow.py. For an interrupted run append --resume reports/shadow_v12d17_<id>. Completed runs are rejected. The SQLite journal stores timestamped signals and outcomes separately. The simulator delivers labels at end60. No receipt times were observed. Feed is a scheduled outage simulation. Daily bias is mean forecast minus truth over scored rows. Predictions parquet joins truth retrospectively. Day numbers count UTC days since Unix epoch.

## D.18

Run .venv\Scripts\python.exe scripts/liquidity_ticks.py and .venv\Scripts\python.exe scripts/tick_restart_smoke.py. Stable timestamp sort within UTC day. D.12 eligible grid, separate D.10 path reconstruction, D.17 chronological feedback. Verify strict prefixes before noon and independent nominal parity. Process replacement rebuilds the entire UTC day and resumes the score journal at the saved cursor. Synthetic gap only in memory.

## D.19

Run .venv\Scripts\python.exe scripts/liquidity_stream.py or add --pause-first then use --resume reports/stream_v12d19_<id> in a new process. Verify source SHA even on resume. Run scripts/stream_cadence_smoke.py with the same interpreter for short one-second cadence. Last incomplete second remains buffered. The last signal can be pending until its label window closes. Scores and timing rows commit with state every eight full batches or at day close. Checkpoint contains quote overlap, cooldowns, spacing, pending signal, offset, history and cursor. Full output comparison loads the reference separately.

## D.20 independent simulation clock

Run .venv\Scripts\python.exe scripts/liquidity_clock.py for September parity and scripts/clock_cadence_smoke.py with the same interpreter for timing. Then run scripts/clock_restart_smoke.py with the cadence report directory as argument to recover pending feedback on a copy. Use the same .venv. Only forecast and signal metadata enter publication. Feed archived D.19 labels through a separate scheduled queue. For unavailable labels the recorded end is the synthetic 62-second expiry. For known labels receipt is end60 or end60 plus five minutes. Carry receipts across UTC midnight. The simulation visits seconds 1 through 86399 of each selected UTC day and excludes the midnight boundary. Empty heartbeats include inactive market periods. No quote transport latency is assumed.

Bulk scores computed in bounded blocks before simulated dispatch. Only the short cadence smoke test measures incremental feature calculation through SQLite commit. Its clock starts with ticks in memory and excludes source reads, network, MT5, real scheduling jitter and time to wait for the second to close. These observations cannot establish real execution latency.
At the last simulated second, preserve unresolved feedback beyond the observation window. Audit the pending ID set against expected receipt times. Use --audit with a completed journal directory to write an independent read-only verification report.

## D.21

Run .venv\Scripts\python.exe scripts/liquidity_recovery.py. Resume an interrupted run with --resume reports/recovery_v12d21_<id>. Completed runs reject resume. Only the test subprocesses intentionally terminate via os._exit. No OS shutdown. The normal scenario consumes September, the paired outage drill uses Sep 1-2. Drop Sep 1 ticks in [14:00:20,14:30:20) UTC in memory only. Reconstruct changed event labels separately from the filtered tick fixture. Earlier feedback may arrive during the outage. Require 1020 seconds after first returning quote before publication. Resumption may re-read source bytes for checksums and the offline evaluator. No October inputs or post-period receipt drain.

## D.22

Run .venv\Scripts\python.exe scripts/liquidity_durable.py and .venv\Scripts\python.exe scripts/durable_smoke.py. The month driver supports --resume reports/durable_v12d22_<id> for unfinished runs. It reads the D.19 input hash manifest, rebuilds raw model scores in daily replay and processes quotes one completed second at a time. D.21 results are the post-run oracle. No HGB training or changes to decision rules. Signal time uses last spread strictly before the second boundary. Accept entry at 200 to 2000 ms. Include quotes exactly at the 60 s exit. A late entry, internal gap over 30 s or stale exit over 2 s invalidates the outcome. Valid outcomes arrive after a simulated additional 300 s. Exhaust the September clock only. The drill warms the prefix on September 1 before switching to one-second feature calculation at 03:00 UTC for ten minutes. It intentionally terminates two child processes.

## D.23 regular session and delivery

Use .venv\Scripts\python.exe with scripts/liquidity_session.py, then scripts/session_monitor.py reports/session_v12d23_<id>. Independently run scripts/session_delivery.py. The regular US cash session is a monitoring window, not the CFD trading schedule. On Sep 1 process (13:30,20:00] UTC second closes with the D.22 incremental adapter. The prefix through 13:30 uses feature-only warmup. Reopen SQLite state at 16:45 UTC with model in memory. Report service excluding restart separately from simulated lag including restart. CPU time is aggregate process time. Sample Windows working set every minute. Peak includes setup. Diagnostic collection and test workloads can affect timings.

For the backlog calculation, completion equals service time plus the later of packet arrival and preceding completion. Count earlier unfinished seconds and their ticks at each scheduled close. The final stress delay is drained beyond the last close in simulated delivery time. The separate reorder drill uses the D.20 feature-only adapter for speed, releases packets in timestamp order and preserves market timestamps. The 3 s delay every 30 minutes is a stress assumption. It does not measure live slippage. Stop the reorder drill on a missing packet beyond its limit.

Join local D.7 calendar groups only after replay by absolute distance within 900 seconds for descriptive monitoring. This includes future scheduled context of uncertain vintage. It must not be used by the predictor. Audit gaps above 30 seconds between successive quotes and after last quote within selected UTC days. Do not infer outages before first observed quote. [Nasdaq regular market hours](https://www.nasdaq.com/market-activity/stock-market-holiday-schedule) and [Nasdaq Labor Day alert](https://www.nasdaqtrader.com/TraderNews.aspx?id=ETS2026-47) apply to equities. [Vantage trading hours guidance](https://www.vantagemarkets.com/quick-question/can-i-place-trades-at-any-time-or-only-during-market-hours/) requires instrument-specific checks. No verified September NAS100.r holiday timetable was available.

## D.24

Run .venv\Scripts\python.exe scripts/liquidity_availability.py and .venv\Scripts\python.exe scripts/availability_smoke.py. Day runs use feature-only bounded blocks before chronological dispatch. Independent tick windows use D.22 one-second processing after a historical prefix, Sep 4 15:38-16:08 UTC, Sep 7 01:40-02:18 and 19:58-23:59:59 UTC. Compare raw scores because window-specific calibration starts cold. Accept up to 3 s of lateness inclusively. After expiry mark the absent packet explicitly, reject stale delivery and invalidate overlapping paths. Silence threshold is strictly over 30 s. Rebuild guard waits 1020 s from first returning quote after each interruption. Confirmed closures require a supplied NAS100.r interval with provenance. Empty intervals are never filled from holiday guesses.

Use the [Nasdaq Labor Day alert](https://www.nasdaqtrader.com/TraderNews.aspx?id=ETS2026-47) as cash-equity context only. [Vantage trading hours](https://www.vantagemarkets.com/quick-question/can-i-place-trades-at-any-time-or-only-during-market-hours/) vary by instrument. D.7 schedule proximity is retrospective. Archived groups are not evidence of live publication availability.

## D.25

Run .venv\Scripts\python.exe scripts/liquidity_receiver.py then .venv\Scripts\python.exe scripts/receiver_settlement.py reports/receiver_v12d25_<id>. See docs/plans/V1.2D.25_RECEIVER.md. The drill primes tick features from September 1 but starts calibration cold. Source events are deterministic with stable sequence IDs. The replay restarts a child at the durable sequence and resends its last acknowledged input. Six intentional process exits test transactions before and after release or expiry and during reconstruction. The extension uses SQLite backups and verifies pending feedback against tick-derived paths. Calendar timestamps are retrospective observations only.

## D.26

Follow docs/MACRO_CALENDAR.md. Never use future-indexed revisions. Snapshot time, event schedule and RSS publication have independent meanings. Do not assign retrospective availability to a manual transcription, a feed history entry or a later import. Keep prospective captures separate from D.7 historical schedule proxies. Report source failures and last successful receipt. No model selection or trading use.

## D.32 offline virtual positions

Run `.\.venv\Scripts\python.exe scripts\paper_ledger.py` from the project root. The smoke check verifies the D.25 September 1 tick checksum and uses the D.30 NAS100.r contract fields. The two fixed UTC decisions at 13:45 and 13:47 are mechanical BUY and SELL inputs. No predictor, calendar feature, demo connection or order API is involved.

The ledger permits one position. Signals while busy are logged and skipped. Buy at ask and sell at bid. The first quote at least 200 ms after the decision fills entry. Net liquidation points include spread, 0.25 adverse points per fill and 0.5 points round-trip commission, following the earlier validation scenario. The first net touch of +10 or -10 points, or the first quote at or after 60 seconds from entry, triggers a virtual close. Fill on the first quote at least 200 ms later even after reversal. Unlike research.validation.trade this avoids filling a timeout on an earlier quote. These synthetic triggers are not broker stop orders.

Scenario assumptions are 10,000 EUR starting capital, 0.1 lots, 1 contract unit per lot, 0.90 EUR per USD and 5% notional margin at entry including a check for immediate liquidation costs. Neither FX nor margin is a contemporaneous broker observation. Drawdown uses tick-level net liquidation equity. No swaps, forced liquidation, partial fills, depth or variable FX. Gaps over 30 seconds, malformed quotes and unfinished positions invalidate the run.

Report paper_v12d32_000896f6105745b1ad79424c44529403 processed 943 ticks. Two exits yielded -0.58 and -1.208 USD. Simulated ending equity was 9998.3908 EUR and peak-to-trough drawdown 1.6173 EUR. This checks bookkeeping only. 51 targeted tests passed including delayed reversals, costs, lot sizing, insufficient margin and malformed inputs. No genuine NTL30 trace was available. Keep this ledger isolated from the bridge.

## D.33 execution sensitivity

Run `.\.venv\Scripts\python.exe scripts\paper_stress.py` from the repository root. This deterministic offline drill reuses the D.32 checksum, decisions and 943 ticks. Two directions, three exit triggers and two post-trigger paths gave 12 comparisons against research.validation.trade. Entry and trigger times and trigger P&L matched. Six reversals produced different fills after the additional 200 ms exit latency. Unchanged paths matched. These paths include an exact expiry tick and do not establish parity for sparse timeout quotes.

The Cartesian grid uses 50/100/200/500/1000 ms per leg, adverse slippage 0.10/0.25/1.00 points per fill and 0/1/3 points added to ask with bid fixed. Each cell runs with and without illustrative EUR 1 position and EUR 1.50 daily budgets. Fixed slippage per run is a sensitivity assumption. The 90 runs share the same two arbitrary decisions and give no independent evidence of strategy performance.

Limits apply to a single UTC day. At fill, reject if the larger of immediate round-trip cost and planned net stop loss exceeds either the position budget or remaining loss capacity relative to starting balance. Gains increase remaining capacity. On equity breach, latch the halt through the end of replay, trigger a delayed close unless one is pending and block subsequent entries. Gaps between quotes and movement during exit latency can exceed the budget. No guarantee of bounded loss.

Report paper_stress_v12d33_ba2874f95d1f4843888ea1351f4b7023 recorded 90 unrestricted and 65 guarded fills with 25 daily budget rejections. Net EUR range was -2.5767 to -1.3752 unrestricted and -1.9242 to -0.612 guarded. In 18 of 45 guarded runs marked equity reached the daily threshold and 16 finished below it. Baseline replay paper_v12d32_d35e6a26b1e74196bf96a3f596992187 reproduced the original event ledger. 56 targeted tests passed. No genuine NTL30 trace found.

## D.34 preventive sizing

Run `.\.venv\Scripts\python.exe scripts\paper_reserve.py` with the D.33 report referenced in the script and the five September partitions. See plans/V1.2D.34_RESERVE.md for fixed assumptions. The ledger rounds down to the volume step after applying risk, cash, margin and broker constraints. Reserve points reduce size without changing the execution price. A spread filter checks the last strictly preceding quote. The spread can change during entry latency.

Report reserve_v12d34_d1491f7b99fe4c0a927942e5aebd0cbb used 3,778 ticks. Of 16 D.33 close-time daily breaches, 15 were already above budget at trigger. Seven worsened in transit. D.34 uses different budgets and dates. For 225 paths per arm, unfiltered sizing without reserve recorded 360 exits, 99.6 cumulative lots and three daily breaches at close. Adding reserve produced 360 exits, 72 lots and zero breaches. With the spread cap both arms had 240 exits and zero breaches, with 68 and 48 lots respectively. Net stop overruns remained at 54 without the cap and 18 with it in either sizing mode. Two of ten distinct decision times lacked fresh quotes (September 2 and 8 at 13:47 UTC). Paths share observations. Small sample and exposure differences preclude claims of protection or profitability.

65 targeted tests passed after correcting a synthetic margin case. D.33 rerun paper_stress_v12d33_821bfbadfa8a421eb9c1d01b2851e632 reproduced aggregate ranges and counts. No demo timing trace available.

## D.35 matched daily replay

Run `.\.venv\Scripts\python.exe scripts\paper_daily.py` with six threads. See docs/plans/V1.2D.35_DAILY.md. Report daily_v12d35_5119937f649f453cbe171fc1d81e2a00 contains the 66 daily ledgers, source hashes and summary. Each day starts fresh. Summed hypothetical EUR results do not represent compounded returns. One BUY at a fixed clock time tests execution only.

All 53 executed pairs moved from 0.3 lots to 0.2 with reserve. Thirteen stale quotes prevented entry. The mean paired EUR difference per opportunity was +0.364 (daily percentile bootstrap 95% interval +0.234 to +0.494). A 0.2-lot cap exactly reproduced all 53 reserved outcomes. Both had 17 stop overruns, like the baseline. The additional spread filter rejected one trade. Mean loss among four worst opportunities fell from EUR 3.607 to EUR 2.404 with either size reduction. The baseline lost EUR 72.0333 in aggregate, reserve and cap each lost EUR 48.0222, the spread-filtered arm lost EUR 45.7308. Do not infer strategy value or a distinct reserve advantage.

The 12:30 minus 12:20 UTC five-second maximum mid jump difference averaged -0.118 points on 17 of 36 scheduled days (95% interval -0.646 to 0.382) and +0.329 on 10 of 30 other days (-0.147 to 0.914). Sixteen pairs lacked only the control, eleven only the target and twelve both. Missingness may select more active periods. No control had a calendar cluster within one minute. Calendar labels are retrospective. Volatility regime counts at decision were NORMAL 54, LOW 9, HIGH 2 and EXTREME 1. No regime-specific rule justified. All availability stamps preceded the decision. 69 targeted tests passed. No genuine NTL30 trace found.

## D.36 retrospective calendar and quote coverage

Run `.\.venv\Scripts\python.exe scripts\gap_audit.py` with the D.35 report and partitions. See docs/plans/V1.2D.36_GAPS.md and reports/gap_v12d36_4682a0fff6414c7089e1554c7666c629/report.json. All 132 baseline window values including missing results matched exactly. At 1000 ms, 43 target and 38 control windows passed, with 27 complete pairs. First failing gaps (target/control) were the interval straddling the start (8/5), interior (14/21) and tail (1/2). No attribution to market inactivity versus capture loss is possible from these quotes. Pre-signal stale counts were 24, 13, 4 and 0 at 500, 1000, 2000 and 5000 ms respectively. Do not relax execution freshness based on coverage.

At five seconds, paired counts were 2, 27, 61 and 66. Among scheduled days the 2000 ms comparison averaged -0.050 index points across 35 pairs (daily bootstrap 95% interval -0.433 to +0.346). At 60 seconds no pairs passed 1000 ms. Only 4 scheduled pairs passed the 15-second window at 1000 ms. Its negative interval did not persist at looser thresholds. These are exploratory overlapping comparisons. Empty cells have no mean. Of 36 scheduled days, 22 combined multiple heuristic families, including CPI with real earnings. No release-specific causal inference.

Employment Situation and CPI schedule anchors agreed for all eight BLS calendar entries at 08:30 New York time in [March](https://www.bls.gov/schedule/2026/03_sched.htm), [June](https://www.bls.gov/schedule/2026/06_sched.htm), [July](https://www.bls.gov/schedule/2026/07_sched.htm) and [August](https://www.bls.gov/schedule/2026/08_sched.htm). Dates were manually transcribed for the audit. This does not verify actual publication, prospective availability or broker tick clock alignment. 78 targeted tests passed. No genuine demo trace found.

## D.37 historical clock and coverage

Run `.\.venv\Scripts\python.exe scripts\clock_provenance.py`. The final report clock_v12d37_c18963a2f63d415a86b89e94218cbb4d extends the first pass with M5 checks on dates showing M1 price or coverage discrepancies. A completed audit can contain anomalies. Metadata times refer to collection attempts, never receipt times for individual ticks. The collector supplies timezone-aware UTC endpoints and filters to half-open days. See [MT5 tick range](https://www.mql5.com/en/docs/python_metatrader5/mt5copyticksrange_py) and [MT5 rates range](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesrange_py). Common timestamps in broker products do not independently establish absolute UTC alignment.

Of 304 days from December 2025 through September 2026, 216 had both series and 88 had empty records for both, including weekdays December 25 and January 1. Empty is not evidence of exchange closure. Count, first and last stamps and maximum gap matched the saved manifest records. 57,179,353 ticks had no invalid quotes, timestamp inversions, tied milliseconds or seconds field disagreements. All 66 D.35 tick hashes matched. There were 46 intraday gaps over 30 seconds. No order execution inference.

294,663 minutes overlapped. Bid OHLC disagreed on 60 and tick counts on 12,059. Counts can differ even when OHLC agrees. Only sampled mismatch timestamps are included in each report row. M5 was checked on three exception days. The 12:20 through 12:30 UTC minute band is a coverage diagnostic, not a reconstruction of every D.35 trade. 82 targeted tests passed.

## D.38 reconstruction and retrospective mask

Run `.\.venv\Scripts\python.exe scripts\exception_mask.py` from the root with D.37 and D.1 archives present. Use only a directory with report.json status complete. Initial run mask_v12d38_b6fc663c9fc241e7b18174463d012969 stopped on missing labels. The completed run mask_v12d38_cc985308ae594706a6df8958b1780f52 follows the existing finite-label rule. 85 targeted tests passed.

bid_m1_2026-08-28.parquet contains 1,380 occupied UTC minutes (time in seconds), bid OHLC and observed_ticks. All 101 original overlapping prices and all 276 aggregated M5 prices agreed. Tick counts are not broker volume. This derived series does not replace original quotes or prove absolute clock alignment.

exceptions.parquet contains 1,279 missing M1 minutes, 5 minutes with bars but no ticks, 60 price disagreements and 46 internal gaps longer than 30 s. Rows may overlap. Gap intervals exclude both observed endpoints. Never use retrospective flags as live features. No cross-day closures or volume-only differences are masked.

Of 506,270 archived March-September 60 s predictions, five had no finite label. No scored horizon overlapped an exception. Brier scores remained 0.01082620 for Ensemble_raw and 0.01094903 for LogTechnical_isotonic. All 132 August 28 signals follow the M1 gap. This does not evaluate missing prediction opportunities or feature history before signal time.

## D.39 signal coverage

Run `.\.venv\Scripts\python.exe scripts\coverage_replay.py` from the original workspace. Uses archived absolute ML and regime paths. Report coverage_v12d39_5103ca73f5454ac2b0482cc7646e61b8 contains three isolated grids and input hashes. August 28 had 9,740 adaptive rows, 6,910 unique side keys and 3,455 distinct timestamps. Reproduced original ATR values, all 264 temporal keys, and exact 132-signal market and prediction grids. In gate order 6,564 rows failed ATR, 70 failed past coverage and 12 failed the offline future target.

Replacing only M1 in ATR construction while retaining the previous 15 bars gave 2,796 eligible timestamps including all original timestamps. Requiring 15 consecutive completed minutes gave 2,789. Both had 2,744 timestamps with all seven balanced past RV windows vs 130 originally. This is coverage conditional on archived ML candidates, not 2,664 new predictions. No fitted model, calendar or archive was changed. Full rolling-feature equivalence and genuinely prospective eligibility remain unverified. The adaptive dataset itself selects on future label availability and temporal targets require future quotes. Do not feed these eligibility flags to live inference. 89 targeted tests passed.
