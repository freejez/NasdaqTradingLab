# Market Regime Engine V1 — experimental
Run from project root with the native ARM64 environment (numpy, polars >=1.21, plotly, pandas, pytest). No MT5 connection required.

    .\.venv\Scripts\python.exe -m pytest tests/test_regime.py -v
    .\.venv\Scripts\python.exe scripts/analyze_regimes.py --start 2026-01-05 --end 2026-01-06 --workers 2

End date exclusive. Source defaults to live NAS100.r ticks directory. Output reports/regime_*/features/YYYY-MM-DD.parquet, daily_regimes.csv/parquet, daily_volatility.csv, config.json, offline regime_report.html.

Features are available at available_ms (end of UTC second), NOT quote_ms. Join to trade decision time backward on available_ms within the same day and segment, never across gaps. Short empty seconds are forward-filled for calculation only; output contains seconds with actual quotes. Daily counts therefore measure quoted seconds, not elapsed time. Gaps reset indicators; EMA/ATR also reset daily, so long EMA (especially M15/200) will be unavailable. EMA distance is measured at last completed candle. Brownian denominator uses 900 prior one-second returns ending before impulse; not a normality claim. Shock counts threshold crossings, not C01 trades. Regime thresholds are provisional relative-volatility and efficiency heuristics. Recovery is position within rolling range. Only volatility, direction and structure classified in V1. No trade simulation or event-level benchmark yet. Do not use October or December 2026 for tuning.

Validation status: syntax checked only; Polars unavailable in build environment, so runtime tests must be run locally before use.
