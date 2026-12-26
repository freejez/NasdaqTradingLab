# Advanced Volatility Baselines V1.2B
Research only. Requires existing native Python environment with numpy, pandas, polars, scipy, scikit-learn, threadpoolctl, tzdata and pytest. No MT5 connection.

Run from project root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_volatility_baselines.py -v
.\.venv\Scripts\python.exe scripts/train_volatility_baselines.py --source reports/predictive_dataset_v124 --output reports/volatility_smoke --horizons 60 --months 2026-03 --max-train 50000 --threads 6 --calendar-proxy
.\.venv\Scripts\python.exe scripts/train_volatility_baselines.py --source reports/predictive_dataset_v124 --output reports/volatility_v12b --horizons 5 15 30 60 120 300 600 --threads 6 --calendar-proxy
```
Output must not exist. Omit calendar-proxy for technical-only run. Default months March–September 2026. max-train 0 uses all eligible training rows. Calibration and test are never sampled. All models share finite balanced target, same-horizon past RV and EWMA rows; other missing features are imputed from train only for linear models, handled natively for HGB. Strict evaluation uses same fitted models on strict-valid subset, not a separate fit. Conservative 600-second purge from source label_end_ms. No raw timestamp or future quality fields in features. NY local hour median is an hourly seasonal baseline, not exchange holiday-aware session classification. Economic proxy models are exploratory and excluded from technical winner selection. HGB hyperparameters selected by calibration MAE; no test selection. Log models are back-transformed without bias correction. No ATR in market source; ATR and neural comparisons deferred. Daily error sums allow paired day-block uncertainty analysis later. No live trading or PnL claims.

Reports: metrics.csv (per fold/horizon/model/subset), daily_errors.csv (paired daily sums), folds.csv (counts and calibration-selected technical model), config.json (written on completion). Skill = 1 - model MAE / baseline MAE. NaN correlation for constant predictions is expected. Synthetic tests cover split, DST, metrics and full model fold; actual parquet integration not tested in delivery environment.
