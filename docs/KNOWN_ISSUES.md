# KNOWN ISSUES

README-predictive.md flags invalid quotes and onset discrepancies. Dense reconstruction drops invalid quotes and restarts after gaps over 30 s. Daily boundaries truncate horizons. Temporal signal selection limits coverage. Calendar and event histories are retrospective proxies. No Git metadata in workspace.

Smoke covers one month and one horizon. Multi-horizon projection was tested synthetically. Day bootstrap ignores dependence across days. Input fingerprints use metadata for parquet, not content hashes. Resume assumes committed files remain intact. Daily reconstruction uses valid quotes only. Exposure is a signal-based approximation. Earlier smoke retained in reports/shock_v12d1_7cd71402950040f1bb5d23dce623a6b6 before bootstrap and projection updates.
Full run update. Initial run e3f9eb20d313492eb4de0914515c292f stopped before committing March when floating-point projection produced 1.0000000000000004. Bounds and monotonicity correction tested and full rerun completed. Earlier single-month limitation applies to smoke only. Candidate comparisons remain exploratory.

D.3 found outcome-dependent inclusion in scripts/research_adaptive.py and scripts/build_temporal_dataset.py through adaptive.label and temporal.targets. Both can drop candidates using future tick availability. D.1/D.2 results are conditional on that sample. Frozen fitting inherits this selection. D.3 reconstructs inference without future availability filters. Omitted external ATR eligibility also changes the population. The original D.3 rehearsal stopped on an exact midnight endpoint on September 22. The rerun excludes the next day's boundary. No receipt-time or execution validation.

D.4 historical overlap estimates combine eligibility, label censoring and feature recomputation effects. Prefix invariance checks one cutoff per UTC day. The D.4 provisional run shock_v12d4_c9358cf8e7e34adfb12a993463c52b57 was stopped during July after finding a 15 s label ending exactly at the August boundary. Use the corrected rerun only. The regression test and output validator check strict month-end purging. Live feed delays and unobserved quote revisions remain untested.

D.4 final refit blocked by 18 September positive rows at 5 seconds. The first fallback attempt wrote only fold counts because the original training function persisted models only for the final refit. The corrected fallback serializes all seven bundles. The incomplete fallback_ef8f3a3c4ad24bad8c27dfb250cc8642 directory is retained for audit. Use frozen/manifest.json only. D.4 is not independently validated.

D.9 uses historical executable-side quotes and assumed execution frictions. Actual fills, position sizing, margin changes and account P&L cannot be inferred. Three D.8 alerts lack complete comparable executions. Descriptive 1 s paths can have 1,631 instead of 1,632 valid observations at intermediate seconds due to quote staleness. Calibration on all eligible quiet signals differs from the alert-selected test distribution. Adjusted intervals are approximate and limited to the specified family, not the entire research history.

D.10 matching covers 777 of 1635 alerts. Conditioning on past volatility and prior nonalerts restricts generalization. Observed quote gaps, tick intensity and spreads cannot establish market depth or fill quality. Incomplete paths excluded from comparisons may be informative. Intervals other than the prespecified primary contrast are descriptive.

D.11: fixed quotas can force exclusions in quiet periods. Requiring all 20 quote paths to be valid changes the evaluation population. No outcome availability enters the online choice. The original run risk_v12d11_5aabf7e586c54a779c478e12111275ff stopped on a save signature error. During corrected run analysis, the summary initially referenced an unavailable entry column and then mixed numeric and text regime keys. The final summary verifies actual end timestamps against D.10 and uses text group keys. Use only a summary folder with complete.json.

D.12: MT5 historical schedule uses the previous Etc/GMT-2 conversion. Unverified schedule changes and timing remain possible. A family is assigned by priority when multiple codes share a timestamp. Missing tick coverage may bias event frequencies. Recovery is capped, persistent case prediction is weak. The prefix runner initially imported a missing helper, corrected to v.sha before the successful run. Calendar training emitted a pandas dayofweek deprecation warning.

## D.22 limits

The full September run uses a historical daily feature schedule and an in-memory replay clock. Monthly publication timings omit upstream preparation. Short cadence publication timings include bounded feature work and SQLite commit, exclude transport and waiting for a second to close. Restore timing excludes process and model loading. Exact most recent packet and previously committed event packets are idempotent. Reject older unrecorded packets and conflicting duplicates. A non-event heartbeat after the last checkpoint requires replay on restart. The caller must discard in-memory state after a failed transaction. Local process crash tests do not establish power-loss safety.

## D.23 session scope

A single US cash session and warm prefix cannot establish round-the-clock stability. Timing samples are accelerated replay on a shared machine with ticks already in memory. Working set includes instrumentation, feature state, input queues and accumulated report rows. Rising RSS requires longer observation before drawing conclusions about leaks. The reorder policy handles bounded lateness only. No live MT5 test. Calendar and cash-market holidays cannot establish CFD quote availability.

## D.26

Python HTTP connections blocked locally by WinError 10013. Raw feed end-to-end parsing remains unverified. Strict parser supports a subset of iCalendar and RSS. Unstable publisher IDs, all-day or recurring entries, unexpected time zones and incomplete calendars need review. No automatic freshness cutoff. No background scheduler installed.

## D.37 exceptions

* 2026-08-28 has 101 saved M1 bars starting at 22:19 UTC. 1,279 occupied minutes lack M1 bars. All 276 M5 bid OHLC match ticks. Exclude the incomplete M1 source from full-session validation. Preserve the original. The D.35 execution replay uses ticks.
* 2025-12-26 has five M1-only minutes at 21:29 through 21:33 UTC and a 341.783 s tick gap. Bid OHLC disagrees in 50 common M1 and 12 M5 bars. On 2025-12-05 it disagrees in 10 M1 and three M5 bars. Flag these dates for segment review before using price paths. Do not invent ticks from bars.
* The manifest confirms the August truncation was present when saved. Neither its cause nor the cause of the December discrepancies is established. No independent receipt clock available.
