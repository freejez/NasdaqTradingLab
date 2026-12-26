# ARCHITECTURE

collect_history.py supplies immutable ticks. analyze_regimes.py builds completed seconds. build_economic_context.py enriches temporal signals. build_predictive_dataset.py separates market and execution. train_volatility_baselines.py and train_quantiles.py are sibling experiments. Reuse predictive_quality_core.py for onset reconstruction.

## Python inventory before D.1

- src\ml\engine.py ? aggregate, matrix, models, portfolio, metrics, split
- src\ml\neural.py ? windows, Store, Model, loss, split, portfolio
- src\ml\neural_v11.py ? split4, task_loss, metrics, barrier_metrics
- src\ml\research_v2.py ? routes, bins, boundary, choose_threshold
- src\ml\temporal.py ? window_indices, targets, load_window
- src\research\adaptive.py ? bar_features, enrich, events, label, segments
- src\research\conditional.py ? signals, outcomes, study, rows
- src\research\engine.py ? quality, features, dynamics
- src\research\regime_opportunity.py ? enrich, metrics, analyze
- src\research\validation.py ? trade, day, bootstrap
- src\research\regime\engine.py ? features
- scripts\analyze_economic.py ? utc_ms, number, study, main
- scripts\analyze_economic_impact.py ? day, clusters, window, distance, write, main
- scripts\analyze_high_confidence.py ? main
- scripts\analyze_market.py ? main
- scripts\analyze_regimes.py ? work, main
- scripts\audit_data_quality.py ? grid_quality, accepted, dense_shocks, shock_label, main
- scripts\audit_economic_context.py ? audit
- scripts\audit_ml_dataset.py ? 
- scripts\audit_temporal.py ? 
- scripts\benchmark_ml.py ? 
- scripts\benchmark_neural_qnn.py ? 
- scripts\benchmark_qnn.py ? 
- scripts\benchmark_torch.py ? 
- scripts\build_economic_context.py ? read, context, labels, main
- scripts\build_predictive_dataset.py ? build, day, main
- scripts\build_temporal_dataset.py ? main
- scripts\check_qnn.py ? 
- scripts\collect_history.py ? days, bounds, safe, fetch, save, main
- scripts\create_hardware_test_model.py ? 
- scripts\inspect_market.py ? inspect_account, inspect_symbol, inspect_margin, inspect_ticks, inspect_bars, main
- scripts\inspect_qnn_devices.py ? 
- scripts\predictive_quality_core.py ? grid_quality, accepted, dense_shocks, shock_label, main
- scripts\prepare_ml_dataset.py ? main
- scripts\research_adaptive.py ? work, main
- scripts\research_ml_v2.py ? ms, main
- scripts\research_opportunities.py ? main
- scripts\research_regime_opportunities.py ? work, main
- scripts\train_ml_models.py ? ms, main
- scripts\train_quantiles.py ? ordered, pin, calibrate, temporal, evaluate, fold, main
- scripts\train_temporal.py ? main
- scripts\train_temporal_v11.py ? main
- scripts\train_volatility_baselines.py ? ms, split, temporal, metrics, run_fold, main
- scripts\validate_strategies.py ? worker, write, main
- tests\test_adaptive.py ? test_bar_availability, test_label, test_gap, test_er
- tests\test_collect_history.py ? CollectorTests
- tests\test_conditional.py ? test_buy_spread_and_first_hit, test_flat_spread, test_crossing, test_incomplete
- tests\test_data_quality.py ? test_regular, test_stale, test_gap, test_dense, test_missing
- tests\test_economic.py ? test_utc, test_missing, test_study
- tests\test_economic_context.py ? test_strict, test_proxy, test_labels, test_gap, test_history
- tests\test_economic_impact.py ? test_cluster, test_window, test_distance
- tests\test_ml_engine.py ? test_aggregation, test_split, test_portfolio, test_registry
- tests\test_ml_research_v2.py ? test_routes, test_boundary, test_bins, test_no_trade
- tests\test_neural.py ? test_shapes, test_masks
- tests\test_neural_v11.py ? test_tasks, test_split, test_metrics
- tests\test_predictive_dataset.py ? test_regular, test_boundary, test_causal
- tests\test_quantiles.py ? test_order, test_pin, test_calibrate, test_interval
- tests\test_regime.py ? ticks, test_causal, test_velocity, test_gap
- tests\test_regime_opportunity.py ? test_causal, test_metrics, test_buckets
- tests\test_research_engine.py ? test_quality, test_features, test_dynamics
- tests\test_temporal.py ? test_causal, test_gap, test_targets, test_incomplete
- tests\test_validation.py ? test_trade, test_bootstrap
- tests\test_volatility_baselines.py ? test_purge, test_metrics, test_dst, test_fold

## Shock V1.2D.1
scripts/train_shocks.py reads daily market, ticks and regime files. Economic fields already accompany market rows. day reconstructs dense labels, join aligns exact completed seconds, fold fits separate horizons. Month directories contain original and projected forecasts, reliability, daily errors, paired differences, event summaries and episode records. Temporary files are replaced individually. done.json commits a month. Resume compares source size and modification time, engine hashes, versions and settings. tests/test_shocks.py exercises the pipeline.
