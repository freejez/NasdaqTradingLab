# Roadmap

1. Preserve all D.4-D.26 results and the evaluated October period. December 2026 remains sealed.
2. D.12 complete. No verified incremental calendar-specific advantage. Clock-only indicator remains an offline research candidate. Do not deploy event-duration estimates.
3. D.13 complete. Gain depends on June. Keep the indicator offline.
4. Maintain prospective timestamped archives separately from research models. No trading orders.
5. D.14 complete. Hourly calibration improves pooled historical Brier even without June. Keep offline.
6. D.15 complete. Better than rolling prevalence. High probabilities remain overconfident. See SHADOW_READINESS.md.
7. D.16 complete. Retain the D.14 intercept. High probabilities remain unreliable and concentrated in June.
8. D.17 complete at archived probability level. Exact restart and outage parity. Keep offline.
9. D.18 complete. September batch replay and day rebuild on restart matched the archive.
10. D.19 complete. Bounded tick overlap, restart and chunk parity verified offline.
11. D.20 complete. Immediate signal publication, heartbeat and deferred receipt parity verified in simulation.
12. D.21 complete. Unified bulk checkpoint parity after five forced exits and a 30-minute feed loss.
13. D.22 complete. Durable individual publications and independent tick outcomes matched September. Short incremental replay survived process exits.
14. D.23 complete. One regular session verified, no nominal backlog. CFD closure status unknown for eight September silences.
15. D.24 complete. Bounded reordering, explicit loss and repeated gap recovery exercised. Broker-specific closure evidence remains unavailable.
16. D.25 complete. Atomic receiver and delivery recovery matched uninterrupted replay after six forced exits.
17. D.26 implemented and verified offline. Five public feeds configured. Local HTTP blocked. No live snapshots.
18. D.27. Validate initial genuine feed captures and source continuity. Implement stale-feed warnings, publication change handling and idempotent Shadow alerts. Keep all data observational. Network-independent tests can proceed while live connectivity remains unavailable.
19. D.27 offline monitor and read-only MT5 Expert compiled. See MACRO_CALENDAR.md. Next verify actual feed payloads and continuity, then test display, stale bridge and recovery on a demo chart with trading disabled. No prospective captures yet.
20. Before an order-capable Expert, specify directional hypothesis, entry and exit, risk limits and broker costs. Require chronological out-of-sample evidence after costs with uncertainty and independent execution checks. Demo orders require separate authorization.
21. D.28 offline dashboard compiled and replayed. See SHADOW_READINESS.md. D.29 should measure missed short-lived states under real timer cadence, verify bridge loss and recovery on an isolated demo chart, and validate source freshness. Keep historical scores separate from live charts. A prospective receiver and explicit symbol binding remain prerequisites for live model display.
22. D.29 offline cadence drill and explicit symbol binding complete. Next measure actual timer jitter and file replacement latency under bounded local observation, verify stale and reconnect states on an isolated demo chart, and check broker symbol specifications before any cross-symbol use. Public source capture remains blocked.
23. D.30 local 60-second drill and archived contract comparison passed. Demo-only diagnostics compiled. Next validate on a dedicated demo chart, reconcile NTL30 frame IDs against a bounded writer journal, and repeat under sustained load. Keep prospective risk display disabled until source identity and timing are verified. Economic feeds still unavailable locally.
24. D.31 bounded writer and demo log reconciliation tested offline. Next verify one genuine isolated demo trace and resolve any missing or superseded frames before using the bridge for virtual positions.
25. D.32 offline single-position ledger verified on synthetic paths and one September tick window. Next compare against the historical validation engine on controlled paths, stress spreads, latency and capital constraints, and verify a genuine demo trace before bridge integration.
26. D.33 offline stress grid complete. Next decompose loss overruns at trigger and fill, test a predeclared execution reserve on additional research days without tuning on this window, and verify demo trace timing separately. No bridge integration yet.
27. D.34 completed offline. Next quantify threshold crossing gaps and stale quotes on more research sessions, compare equal-exposure controls and report day-level uncertainty. Require a real demo trace before bridge integration.
28. D.35 completed. Equal-size control reproduced all reserved fills. Next audit quote gaps and scheduled event timestamps before broader event analysis. Predefine sensitivity checks for missing pairs. Retain the simple fixed-size benchmark and require a real demo trace before bridge integration.
29. D.36 complete. Next independently verify broker timestamp provenance and partition continuity against existing collection metadata. Keep quote freshness fixed and retrospective calendar labels outside models. Demo trace still required.
30. D.37 completed. Next produce a segment-level exception mask and isolated tick-derived August 28 M1 reconstruction with M5 verification. Keep raw archives immutable and separate retrospective exclusions from live features. Absolute broker clock and demo trace remain unverified.
31. D.38 complete. Next trace upstream coverage loss on August 28 from raw ticks through the feature and eligibility pipeline. Audit rolling lookbacks before any rerun. Keep the reconstructed bars isolated.
32. D.39 reproduced the ATR coverage bottleneck. Next separate online candidate generation from future label eligibility and verify prefix invariance before isolated frozen-model rescoring.
