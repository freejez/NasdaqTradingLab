# Machine Learning Engine V1
Additive research package. Run from project root with existing ARM64 .venv.

1. `python -m pytest tests/test_ml_engine.py -v`
2. `python scripts/prepare_ml_dataset.py`
3. `python scripts/train_ml_models.py --threads 6 --folds 1 --models logistic,hgb_regressor`
4. `python scripts/train_ml_models.py --threads 6`
5. `python scripts/benchmark_ml.py`

Preparation reads one partition at a time, verifies duplicate labels and selected features, aggregates signal counts. Use a fresh --output directory to rerun. Training uses 86 explicitly allowed features, float32 matrix, up to 300000 uniformly sampled training rows per fold (set --max-train 0 for all). Seven expanding monthly folds March–September, purged by 600s after entry. Fixed exploratory thresholds 0.55 and 2 points, not calibrated or optimized. Portfolio takes highest score at each signal timestamp, rejects new decisions until prior exit, no margin or capital simulation. Baseline takes all signals subject to same position constraint, ties favor SELL. Outputs per-fold models, predictions, trades and summary. CPU benchmark uses trusted locally generated joblib files only. No NPU or ONNX implementation yet. No live trading. October/December excluded. Prior exploratory selection means these folds are not final independent tests. No causal proof from timestamp checks. No feature selection or probability calibration in this version. RAM peak not measured; training loads all prepared rows. Costs inherited from adaptive dataset, not recalculated. Tests cover synthetic aggregation, purge, portfolio and feature registry; parquet integration not tested in build environment.
