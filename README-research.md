# NasdaqTradingLab Research Engine V1

Extract into the existing project root (scripts, src, tests). Uses the existing ARM64 .venv; no MT5 connection, no orders, no raw file changes.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_research_engine.py -v
.\.venv\Scripts\python.exe .\scripts\analyze_market.py --start 2026-11-01 --end 2026-12-01
```

End exclusive, UTC. Override --source with the instrument directory containing ticks/. Default is data/raw/live/VantageMarkets-Live_4/NAS100.r. --frames 1,5,10,30,60,300 selects seconds; --gap-seconds 30 is a diagnostic threshold, not a market calendar. Each run creates a separate reports/research_* directory. Open market_report.html with plotly.min.js beside it for offline use. Tables are Parquet; missing dates are not classified as closures. No empty table file is emitted. Features use observed buckets only, preserve tick order and exclude invalid quotes; variation is root sum of squared mid-price changes in index points, excluding long gaps, not annualized volatility. Bucket timestamps denote opening times, so features are only available after bucket close. Daily processing does not bridge midnight. Hourly analysis is UTC, not exchange session classification. No Hurst, conditional probabilities, acceleration or backtesting yet. Raw bar files are not validated in this version. Tests cover numerical core on synthetic arrays; full Parquet/HTML integration requires local Polars installation. Use a short pilot before full year; generated features consume additional disk space. Nonzero exit on processing errors; inspect coverage before using features.
