# NasdaqTradingLab — Agent Instructions

## Mission

Build a scientifically validated, fully local, adaptive algorithmic trading research platform for NASDAQ100 CFDs using MetaTrader 5 historical and live market data.

The primary objective is to discover and validate statistically robust predictive capabilities before implementing automated trading strategies.

Never assume that a predictive model is profitable.

## Project principles

- Research before trading.
- Evidence before assumptions.
- Strict temporal causality.
- No look-ahead bias.
- No data leakage.
- Reproducible experiments.
- Conservative execution cost assumptions.
- Out-of-sample validation.
- Explicit uncertainty estimation.
- Local execution only.
- Preserve existing research results.

## Development environment

- Windows 11 Pro ARM64.
- Microsoft Surface Pro 11.
- Qualcomm Snapdragon X Plus.
- 16 GB RAM.
- Qualcomm Hexagon NPU.
- Qualcomm Adreno GPU.
- PowerShell.
- Python 3.13 ARM64 as the primary research environment.

Virtual environments:

- `.venv`: native ARM64 research, statistics and machine learning.
- `.venv-mt5`: MetaTrader 5 data collection and integration.
- `.venv-dl`: PyTorch and deep learning.
- `.venv-npu`: ONNX Runtime and Qualcomm QNN experiments.

Use `.venv` for statistical research unless another environment is explicitly required.

Default CPU thread count: 6.

For x64 Polars environments, set `POLARS_SKIP_CPU_CHECK=1` when required.

Do not introduce cloud services, paid APIs or VPS dependencies without explicit approval.

## Repository rules

Before implementing changes:

1. Inspect the existing repository.
2. Read the relevant documentation.
3. Inspect actual source code and dataset schemas.
4. Identify reusable components.
5. Produce an implementation plan.
6. Implement the smallest coherent improvement.
7. Execute unit and integration tests.
8. Update documentation.
9. Report results and remaining limitations.

Do not invent dataset columns, file paths, experiment results or existing implementations.

Prefer existing dependencies.

Do not delete historical reports or raw market data.

Do not silently overwrite previous experiments.

## Data integrity

Raw MT5 data is immutable.

All timestamps must use UTC.

Distinguish:

- Market event time.
- Feature availability time.
- Signal time.
- Entry time.
- Label end time.
- Economic event publication time.

A feature must never use information unavailable at prediction time.

All temporal joins must be backward-looking.

Use explicit feature allowlists.

Never automatically use every numeric column as a model feature.

Future labels, execution outcomes, future volatility and barrier outcomes must never become input features.

## Research methodology

Use chronological expanding-window validation.

Separate:

- Training.
- Early stopping, when required.
- Calibration.
- Out-of-sample testing.

Purge overlapping labels across split boundaries.

Fit preprocessing exclusively on training data.

Select thresholds and calibration parameters without accessing test outcomes.

Account for overlapping observations and event dependence.

Use paired daily or block bootstrap methods where appropriate.

Report uncertainty, sample counts and limitations.

Do not treat previously explored periods as pristine holdouts.

## Reserved periods

October 2026 and the collected December 2026 period are reserved for later independent validation.

Do not use these periods for model selection, hyperparameter tuning or threshold optimization without explicit approval.

November 2026 has already been explored.

December 2025 through September 2026 is the existing research period.

## Trading environment

Broker: Vantage Markets.

Research symbol: NAS100.r.

Demo symbol: NAS100.

Account currency: EUR.

Use historical live-account quotes for research when available.

Execution assumptions must explicitly include:

- Bid/ask spread.
- Latency.
- Slippage assumptions.
- Commission assumptions.
- Contract size.
- Volume constraints.
- Margin requirements.

Historical ticks cannot establish actual order execution slippage.

Do not submit live orders without explicit user authorization.

## Experiment infrastructure

Each experiment should produce:

- Unique run identifier.
- Configuration file.
- Input dataset references.
- Feature allowlist.
- Model parameters.
- Random seeds.
- Fold definitions.
- Progress logs.
- Training duration.
- Metrics.
- Daily error statistics.
- Out-of-sample predictions.
- Checkpoints where appropriate.
- Completion status.

Support resumable experiments when practical.

Resume operations must validate configuration compatibility.

Write results atomically.

## Model selection

Prefer simple, robust and interpretable models when their performance is comparable to more complex models.

Always compare against meaningful baselines.

Deep learning and NPU acceleration are optional optimizations, not project requirements.

Do not optimize inference hardware before establishing predictive value.

## Current development priority

Implement Shock Probability Engine V1.2D.1.

Read `docs/plans/V1.2D.1_SHOCK_PROBABILITY.md`.

Reuse the existing Predictive Dataset Engine V1.2A.4, Market Regime Engine and economic context datasets.

No new MT5 collection should be required for the initial implementation.

## Communication

Report technical findings clearly.

Distinguish verified facts from hypotheses.

Never claim that tests passed unless they were executed.

Never claim that an artifact exists unless it was created.

Never claim that an implementation is complete when only a plan exists.

Document failures and unresolved issues.

The user communicates in French. Source code, technical identifiers and repository documentation may use English.