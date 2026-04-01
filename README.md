# Regime-Adaptive Ensemble Learning for Financial Market Forecasting

Project: Regime-Adaptive Ensemble Learning with Multi-Granularity Sentiment Fusion  
Author: AKHILA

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
2. pip install -r requirements.txt
3. python scripts/run_pipeline.py
4. python scripts/verify_predictions_dates.py
## 🧠 Methodology

The proposed pipeline consists of:

1. **Data Collection**
   - Historical stock price data (AAPL)
   - Financial news & social media sentiment

2. **Feature Engineering**
   - Technical indicators
   - Sentiment scores using FinBERT
   - Sentiment–technical divergence features

3. **Market Regime Detection**
   - Hidden Markov Model (HMM)
   - Classification into Bull, Bear, and Volatile regimes

4. **Base Models**
   - ARIMA
   - Random Forest
   - XGBoost
   - LightGBM
   - CatBoost
   - LSTM

5. **Regime-Adaptive Ensemble**
   - Error-based regime-wise weighting

6. **Meta-Learner**
   - Regime-specific Ridge Regression
   - Final prediction generation

---

## 📊 Experimental Results

The proposed regime-adaptive meta-ensemble:

- Achieves lower RMSE compared to individual models
- Demonstrates improved robustness across market regimes
- Outperforms static ensemble approaches

(See `results/` folder for detailed evaluation outputs.)

---

## 🛠️ Technologies Used

- Python
- Pandas, NumPy
- Scikit-learn
- TensorFlow / Keras
- HuggingFace Transformers (FinBERT)
- TA-Lib
- Matplotlib
- Hidden Markov Models (hmmlearn)
