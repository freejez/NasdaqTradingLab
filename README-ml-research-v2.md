# ML Research V2
Additive package; requires V1 installed. Run from project root.

`python scripts/research_ml_v2.py --diagnostics-only` reads existing V1 predictions and writes calibration bins (not fitted calibration).

`python scripts/research_ml_v2.py --folds 1 --threads 6` runs one month; omit --folds for seven months. Explicit --v1-report selects a report. Default selects latest report with March predictions. Only load trusted local Joblib models. V1 models must match the installed sklearn version and feature order.

Specialized routes overlap when multiple triggers coincide. Each route is simulated independently, not a combined portfolio. For March, fit Dec-Jan, choose threshold on February, evaluate March; subsequent folds expand. Thresholds maximize calibration-period cumulative PnL with at least 50 trades, otherwise no trade. No refit after calibration. Training capped at 200k examples per route by default. Importance uses sampled validation rows, two repeats, and is exploratory; MI uses training rows only. Correlation is descriptive. No automatic feature elimination, fitted probability calibration, sequence dataset, ONNX or NPU execution yet. No capital/margin simulation. October and December remain excluded. All results are research, not live trading signals.

Tests: `python -m pytest tests/test_ml_research_v2.py -v`. Four helper tests passed locally; full integration requires Polars and local V1 artifacts, not available in the test environment.
