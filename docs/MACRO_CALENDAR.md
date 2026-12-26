# D.26 local economic calendar

Run from the repository root with native ARM64 Python. The collector runs only on invocation. It does not configure a Windows task. All runs are separate from tick storage, order submission and predictor inputs.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\macro_archive.py collect
.\.venv\Scripts\python.exe scripts\macro_archive.py collect --sources bls bea fed --cycles 3 --interval 3600
.\.venv\Scripts\python.exe scripts\macro_archive.py index
.\.venv\Scripts\python.exe scripts\macro_archive.py view --hours 48
.\.venv\Scripts\python.exe scripts\macro_archive.py view --as-of 2027-01-07T13:20:00Z --hours 168
.\.venv\Scripts\python.exe scripts\macro_smoke.py
```

The example date is for inspecting schedules. An as-of view can only show locally indexed observations. Polling is serial with at least 60 seconds between cycles. Each source gets its own error record. A failed cycle results in a nonzero exit after all cycles. Review reports/macro_v12d26_*/cycle_*.json and status.json. Snapshot files remain available for index retries. An empty view without a successful capture is an unavailable source, never evidence of a quiet market.

## Public sources

| Key | Official source | Coverage |
|---|---|---|
| bls | [BLS calendar](https://www.bls.gov/schedule/2027/01_sched.htm) | Scheduled economic releases, iCalendar |
| bea | [BEA subscription](https://www.bea.gov/news/schedule/icalendar) | Scheduled releases including GDP and personal income, iCalendar |
| fed | [Federal Reserve RSS](https://www.federalreserve.gov/feeds/feeds.htm) | Monetary policy announcements |
| speeches | [Federal Reserve RSS](https://www.federalreserve.gov/feeds/feeds.htm) | Published speeches |
| eia | [EIA feed directory](https://www.eia.gov/tools/rssfeeds/) | Press releases only |

RSS publication time does not establish an upcoming event. EIA press coverage does not guarantee weekly petroleum release coverage. Census, Treasury, FRED/ALFRED and broker-specific trading hours require separate connectors. Nasdaq holiday context remains in D.23-D.24. No commercial consensus, actual economic values or surprise fields are inferred.

## Storage and chronology

data/macro_snapshots/<source>/<UTC receipt and UUID>/ stores raw bytes and metadata.json. data/macro_calendar.sqlite stores snapshots, revisions and failures. UTC millisecond fields distinguish received_ms, indexed_ms, scheduled_ms and published_ms. Use indexed_ms strictly before the simulated decision. The marker is sampled after parsing and before SQLite commit. For precise live replay also log the time the reader saw the committed row. Each revision references its original snapshot. Health includes last successful receipt, age and last failure. Existing errors remain visible after recovery.

An event identity is source plus UID, RSS GUID or fallback link. Exact repeats do not create a revision. A schedule omission of a future item is UNLISTED, distinct from an explicit cancellation. Rolling RSS omissions do not cancel items. Sequence regressions, conflicting IDs, unsupported recurrence, malformed inputs and ambiguous local times fail the snapshot. Grouping by normalized title and time preserves each contributor. A changed UID may appear as a new event. Treat changes as operational observations requiring source review.

scripts/macro_archive.py exposes shadow(path, at, horizon) and shadow_alert(path, at, lead_ms) in read-only mode. Pass the annotation to the D.25 receiver as part of the original arrival. Persist that input for retries. Recomputing a different payload under the same arrival ID is rejected. No automatic connection to the scoring loop. Check source health before interpreting any alert.

## Validation boundary

On this workstation Python network calls returned WinError 10013 for all five feeds. No live payload was captured. Offline examples are isolated in reports/macro_smoke_v12d26_*. The three manual events use selected facts from the [BEA official ICS](https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics) and [BLS January schedule](https://www.bls.gov/schedule/2027/01_sched.htm). Their wrappers and local timestamps are test artifacts. Do not mix them into prospective history. Test the actual feeds from an authorized network before relying on coverage or enabling regular polling.

## D.27 ShadowObserver

Run from the repository root in separate PowerShell sessions after connectivity is restored.

```powershell
.\.venv\Scripts\python.exe scripts\macro_archive.py collect --cycles 12 --interval 300
.\.venv\Scripts\python.exe scripts\macro_monitor.py --watch
```

The first command polls five public feeds twelve times. Stop the second with Ctrl+C. Default output is data/shadow/NTL_macro.txt in the workspace. For an explicitly installed observation session, copy mql5/ShadowObserver.ex5 into the terminal data directory under MQL5/Experts and point --folder at the terminal's Common/Files directory. Attach with automated trading disabled. No terminal installation was performed. [FileOpen](https://www.mql5.com/en/docs/files/fileopen) documents FILE_COMMON. The observer uses [TimeGMT](https://www.mql5.com/en/docs/dateandtime/timegmt), requires a synchronized PC clock and refuses tester mode. The five UTF-8 lines contain version, epoch seconds, source states, nearest known event within 24 hours and alert summary. The timer checks every two seconds and rejects future or over-90-second timestamps.

Operational defaults are provisional. A 30-second heartbeat does not refresh the archive. NEVER means no successful capture, STALE means receipt at least one hour old, DEGRADED means a failure since the last successful receipt. OK measures transport and parsing only. Times may still be shown from degraded archives. No coverage guarantee. Lead alerts use the nearest reached threshold of 60/30/15/5/1 minutes per source, UID and scheduled time. No catch-up of skipped thresholds. On first start only the last hour of indexed changes is announced. Later ticks consume all new revisions, including removals. The screen only shows the latest heartbeat and can truncate summaries. No delivery acknowledgement.

Use one writer per ledger. For D.25 call annotation(tick(path, ledger, now_ms)) as the alert argument and retry the same timestamp and receiver sequence after interruption. Only the latest timestamp is retryable. The standalone watcher does not start the receiver. SQLite retains all ticks, so review storage before continuous service.

Verification on 2026-12-23 covered 26 targeted tests and 844 checksum-verified retrospective groups in reports/macro_bridge_v12d27_cc74315c5c834cd7a22041ebeeda1d88. This exercised UTC formatting only for historical events. The live attempt macro_v12d26_d7adeb42e1874490bb1758d3aaaef8c0 failed on all five sources with Windows 10013. Vantage MetaEditor compiled the observer with zero errors and warnings. Terminal display remains unverified.
