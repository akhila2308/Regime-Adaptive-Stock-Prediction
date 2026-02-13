# Regime-Adaptive Ensemble Learning for Financial Market Forecasting

Project: Regime-Adaptive Ensemble Learning with Multi-Granularity Sentiment Fusion  
Author: AK

## Overview
This repository implements the pipeline for the IEEE project:
"Regime-Adaptive Ensemble Learning for Financial Market Forecasting
with Multi-Granularity Sentiment Fusion".

Key contributions:
1. Regime-adaptive dynamic ensemble weighting (HMM)
2. Multi-granularity sentiment fusion (hierarchical attention)
3. Sentiment-technical divergence indicators
4. Uncertainty quantification (conformal prediction)
5. Hierarchical explainability (SHAP decomposition)
6. Empirical comparison with LLMs (GPT-4, Claude)

## Structure
- `src/market_ensemble/` — Python package and modules
- `data/` — raw and processed datasets (not tracked)
- `notebooks/` — exploratory notebooks
- `scripts/` — run scripts and CLI entrypoints
- `models/` — saved model artifacts
- `results/` — backtest reports, figures
- `tests/` — unit tests
- `config/` — YAML config files
- `docs/` — paper and documentation

## Quickstart
1. Activate venv:
   ```powershell
   .\.venv\Scripts\Activate.ps1
