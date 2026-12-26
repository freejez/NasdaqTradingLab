# ARCHITECTURE DECISIONS

1. Use market rows to avoid duplicating opposite sides. Exclude execution outcomes.
2. Dense completed-second transitions define events. Regime flags are comparison data.
3. Require exact backward matches for displacement. velocity_60 is mid difference divided by 60 in regime source.
4. Separate retrospective calendar models and retain raw probabilities alongside projections.

## D.21 unified simulation checkpoint

Commit the D.19 bounded feature buffer and event cooldowns, source cursor, D.20 pending IDs and hourly state, receipt schedule, signal/feedback journals and block audit together in SQLite WAL with synchronous FULL. BEGIN IMMEDIATE serializes writes. A cursor mismatch rejects a stale writer. Reopen after rollback to discard uncommitted in-memory changes. The schedule stores due, signal and end timestamps only. Truth is supplied by the offline evaluator on receipt. Check model, inputs and script configuration before resuming. The bulk replay uses 15-minute transaction windows. It cannot provide immediate external publication at this granularity.

## D.22 durable local publication

Use SQLite WAL and synchronous FULL on every forecast or feedback heartbeat. Commit signal, quote cursor, packet digest, open path, settled-but-delayed queue and calibration together. A stale writer must reopen. Keep the highest spread, entry and last valid quote time in each path. Outcomes are computed from arriving quotes. D.21 signal and feedback records are accessed for verification only. The month replay rebuilds the daily feature-only schedule from immutable raw files, whereas the short one-second adapter checkpoints the bounded D.19 feature state. These adapters cannot interchange checkpoints.

## D.25 receiver transaction

Use one SQLite FULL transaction per input, including timer-only inputs. Persist the receiver watermark, buffer, expiry clock, guard, D.22 publisher state, signal and feedback journals, and calendar observations together. Compare a monotonic input sequence even when publication time has not advanced. Validate repeated input IDs against payload digests. Require reopening the receiver after a transaction failure. Existing D.22 and D.24 callers keep their original commit behavior. Persisting the whole feature buffer at each input requires a longer storage and latency study before live use.

## D.26

Append immutable feed observations and source-scoped revisions. Archive raw bytes before parsing. Reindex idempotently and query as of local indexing time. Keep deduplication between publishers in the observation view. Preserve failures, distinct omitted and cancelled states, and a read-only Shadow boundary. No new Python dependencies.
