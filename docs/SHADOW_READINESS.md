# Shadow observation prerequisites after D.15

Offline design only. No connection or orders enabled.

- Freeze model, calibration rule, feature allowlist, hashes and evaluation window before capture. Keep reserved periods sealed. Use a read-only local input and separate append-only logs. No trading interface.
- Record UTC event, receipt, feature readiness, signal, simulated entry, end and outcome receipt times. Require both end and receipt strictly before update. Deduplicate decisions and outcomes. Reject reordered or invalid input.
- Suppress forecasts on feed loss or incomplete features. Invalidate outcomes spanning missing ticks. Require a fully reconstructed feature history after restart. D.15's simulated 15 minutes is not a validated readiness guarantee.
- Persist the active offset, cutoff and trailing history atomically. Check configuration and replay parity after restart. Log age, cold state, missed updates, abstentions and reason. Keep cold and stale scores separate.
- Compare nominal, prevalence and frozen probabilities on shared rows. Track coverage, paired daily loss, session and band reliability, especially above 80%. Report independent days and block intervals. Do not select thresholds on prospective observations.
- Before any prospective connection, verify deterministic offline restart and gap handling on tick replay. No use of these scores for orders or automated filtering.

## D.17 status

scripts/liquidity_shadow.py replays archived Clock probabilities only. Separate SQLite logs and transactional checkpoints preserve pending signals, matured history, cursor and active correction. The finite adapter sorts archived events before replay. Shadow rejects invalid ordering, duplicate feedback, expired history and unmatched labels. Explicit readiness controls abstention. Monthly reset discards prior model history. No automatic gap detector, tick feature reconstruction, live receipt clock or prospective connection. Do not treat 15 minutes as proof of feature readiness. D.15 warmup is a scenario assumption.

## D.18 status

Historical September daily tick reconstruction and two-process score restart validated. Feature state is rebuilt by rereading the day. Batch sort and precomputed paths remain offline only. Need incremental input, actual receipt timestamps and validated post-gap feature readiness before prospective use.

## D.19 status

Incremental ordered input with bounded overlap recomputation. Retain 1020 seconds plus the open second, reject more than 50000 retained quotes. Inputs limited to 8192 ticks. Polars skips unused candles. No replay of earlier feature calculations on resume, although file checksum verification reads source bytes. Pending scores are persisted with outcomes in the scores table once resolved. No independent publication clock, live input or empty-second heartbeat yet.

## D.20 status

signals and feedback are separate SQLite journals. Each committed forecast is visible before feedback. Reopening restores active calibration and pending IDs from state plus journal history. Same last packet is idempotent. Conflicting, late and skipped intra-day heartbeats are rejected. A missing packet or quote silence over 30 s invalidates overlapping pending feedback and arms a recovery guard. The guard waits 121 seconds after a returning quote. Production readiness still requires verified rebuild of all longer input windows. Replay uses an external simulated receipt queue. The scheduler, feature cursor and signal state do not yet share one transactional checkpoint. No live feed, broker clock or trading interface.

## D.21 status

Unified restart verified on historical 15-minute SQLite transactions. Output is visible only after a block commits. Do not equate this with the immediate D.20 publication timing. The offline receipt scheduler references an external historical fixture. Day replay still reads raw input for verification and simulated feedback. A production path needs finer commit boundaries, measured persistence latency and recovery from missing packets without access to future label fixtures.

## D.22 status

Per-publication local durability and tick-derived outcomes verified on September replay. The one-second adapter including feature checkpoints was exercised for ten minutes. Verify extended continuous operation, late data policy and session-aware silences before considering live observation. No MT5 connection or order submission.

## D.23 status

One complete 6.5-hour regular US cash window replayed one second at a time after a warm prefix. Historical parity, mid-session reopen and bounded packet reordering verified. The reorder drill ran separately. No live connector. Holiday flags are advisory and cannot suppress alerts on their own.

## D.24 status

Explicit loss and normal empty packets use distinct states. Suppress publication while reconstructing features. SQLite stores the recovery guard. Reorder queue remains in memory. The transport drill reopens the publisher while retaining the receiver. Its upstream delivery simulator does not establish process-wide recovery of buffered packets. No broker connection.

## D.25 status

Local queue and timer restoration verified under simulated packet reordering, loss and process termination. Replay assumes a stable upstream sequence and recoverable input events. No live MT5 feed or prospective calendar receipt times tested. This was an accelerated short drill, with no power-failure or sustained write endurance measurement.

## D.28 observation dashboard

Run from the project root using the ARM64 environment.

```powershell
.\.venv\Scripts\python.exe scripts\shadow_dashboard.py
.\.venv\Scripts\python.exe scripts\dashboard_replay.py
.\.venv\Scripts\python.exe scripts\shadow_dashboard.py --watch --folder "$env:APPDATA\MetaQuotes\Terminal\Common\Files"
```

The first command writes a single local snapshot. The second isolates September 1 retrospective outputs in a new report. The third is for a future demo display check after confirming the common files location. Install mql5/ShadowDashboard.ex5 in the demo terminal MQL5/Experts folder and attach only to NAS100 or NAS100.r with automated trading disabled. Use one dashboard writer and one chart observer. Stop the writer with Ctrl+C. Expect the stale warning within eleven seconds. No installation or terminal test performed yet.

The EA reads the current chart quote locally using SymbolInfoTick, checks connectivity and approximate server age, and displays ask minus bid in index points. It does not record quotes. Calendar health and UTC countdown come from D.27 with a separate cursor. Continue public feed collection separately. NEVER indicates no validated receipt. The dashboard can show a schedule even if its source is stale. No live shock or regime provider exists in this interface.

The optional --receiver argument accepts a trusted D.25 SQLite path for a single symbol. D.25 is September-only. There is no live risk producer. A read-only query takes the latest delivered second as of the local observation time. Suppress any forecast after five seconds or whenever superseded, missing, rebuilding or invalid. Only the calibrated spread widening forecast is shown. Bar length represents probability rounded to tenths, without trading thresholds. Snapshot polling every two seconds can miss brief states. The JSONL journal records observed changes only. The D.27 ledger retains every tick, so runs should remain bounded. D.28 uses a ten-second bridge timeout and requires synchronized clocks. No execution commands.

The replay dashboard_replay_v12d28_1a45db1d53d7446a9896e064e36508bb checked 1,570 delivery rows including 90 missing packets. Multiple releases at the same arrival share the latest state. Six rows showed scores, 454 had no score, 89 showed missing and 1,021 rebuilding. A delayed forecast and the last missing packet were superseded at release. The replay evaluates each release, not actual EA polling. Windows temporarily denied atomic replacement on the first attempt. Bounded retries resolved it in the rerun.

## D.29 cadence and symbol isolation

Deploy both updated components together. The nine-line file now starts with NTL29| followed by NAS100.r, NAS100 or NONE. The producer requires --receiver-symbol whenever --receiver is provided. This is a declared identity because D.25 has no instrument column. Verify provenance before use. The EA suppresses mismatches and shows score age. Run without a receiver for demo observation until a prospective source exists. No contract equivalence established. The target writer interval is now one second including work time. Use bounded sessions because each heartbeat is retained.

Reproduce with .\.venv\Scripts\python.exe scripts\dashboard_cadence.py. Report cadence_v12d29_3a33aaf916cf4d82a134f428d7bfbbb5 uses the immutable September 1 D.25 control archive. Seven forecasts yielded six visible at delivery. Simulated one-second chart reads and writer phases in 100 ms increments assume exact periodic clocks, instant writes before simultaneous reads and no jitter. A two-second writer showed three forecasts in all 200 phase combinations. One-second and half-second writers showed six in all 100 and 50 combinations respectively. At least one displayed score had already been superseded in 200/200, 45/100 and 10/50 combinations respectively. These are deterministic phase counts from one drill, not independent samples. One second avoids doubling writes again while retaining all six in this simulation. Observation only.

30 targeted tests passed including simulated disconnect, expiry, recovery and symbol mismatch. Updated Vantage build had zero warnings and errors. The wire regression replay dashboard_replay_v12d28_446821a3c3c646b7b4f4a20cff61b392 retains the D.28 harness name. No demo chart, live source continuity or broker equivalence verified.

## D.30 local bridge timing

Run `.\.venv\Scripts\python.exe scripts\bridge_drill.py --seconds 60` with the D.26 archive and both local inspection JSON files present. Each run creates a private report directory. Two local Python tasks use monotonic deadlines one second apart. The reader starts 250 ms after the writer. A 12-second publication pause begins one third into the run. The report retains individual samples, freshness checks and 17 static contract fields. No terminal interaction or quote export.

Run bridge_v12d30_51853ce7c46040a8b30a9f9c81c6db72 passed. All 48 active frames were current. Reads 30 and 31 (zero-based) rejected the stale bridge. Read 32 recovered. P95 publication time including serialization and atomic replacement was 3.98 ms. Reader wake lateness p95 was 4.78 ms and writer lateness p95 was 5.89 ms. Frame age p95 of 271 ms includes the intentional phase offset. This short local check does not measure MT5 transport latency or endurance. Static fields matched between NAS100 and NAS100.r. Keep symbol binding in force. Margin cost and execution equivalence remain unknown.

ShadowDashboard retains NTL29 framing. On an isolated NAS100 demo chart with trading disabled, DemoTiming=true emits up to 300 NTL30 records in Experts per initialization. The first interval is zero. Subsequent intervals measure microseconds between read starts. read_us includes parsing and validation. Compare frame_ms to writer timestamps, stop publication for 12 seconds and verify stale display and recovery. No demo run performed. The D.26 retry macro_v12d26_78dc074001244e119242c28e8c10b2fe recorded five network failures.

## D.31 bounded publication journal

Run `.\.venv\Scripts\python.exe scripts\shadow_dashboard.py --frames 120` for a workspace-only check. For a dedicated demo session, use --folder with the verified terminal Common/Files directory, enable DemoTiming on one NAS100 chart with automated trading disabled and retain a single uninterrupted session starting at sample 1. Keep the receiver disconnected. The command records frames.jsonl after each replacement and creates complete.json after the last frame. An interrupted run cannot be compared.

Run `.\.venv\Scripts\python.exe scripts\reconcile_dashboard.py RUN_DIRECTORY EXPERT_LOG` against the corresponding UTF-8 or BOM-marked UTF-16 trace. Use a single writer. The join uses exact frame timestamps, not terminal log clock estimates. Unseen frames can reflect a truncated observation window. Read time, poll interval and publication duration do not measure end-to-end delay. The five-frame workspace run dashboard_v12d31_cf9098c875a3486db8dbfe07ee64ff35 matched all five synthetic trace entries. No live MT5 trace verified.
The 120-second local rerun bridge_v12d30_0a5534837c4749dab7f03441c825d964 passed with 108 current publications, three stale reads during the pause and recovery at second 52. P95 publish time was 3.87 ms. The targeted suite passed 40 tests.
