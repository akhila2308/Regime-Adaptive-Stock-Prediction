"""
hmm_regimes.py

Train a Gaussian HMM on volatility + momentum features and output regime labels.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Use hmmlearn (already installed in your venv)
try:
    from hmmlearn.hmm import GaussianHMM
except Exception as e:
    GaussianHMM = None

def _prepare_hmm_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare features for HMM:
     - 20-day volatility of daily returns
     - 5-day return (ret_5d)
     - RSI (rsi_14) normalized
    Expects df to include 'date', 'ret_1d', 'ret_5d', 'rsi_14'
    """
    d = df.copy()
    if "date" in d.columns:
        d["date"] = pd.to_datetime(d["date"], errors="coerce")
    # ensure numeric
    for c in ["ret_1d", "ret_5d", "rsi_14"]:
        if c not in d.columns:
            d[c] = 0.0
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)

    # 20-day rolling volatility
    d["vol20"] = d["ret_1d"].rolling(20, min_periods=1).std().fillna(0.0)
    # normalized rsi -> centered at 0
    d["rsi_c"] = (d["rsi_14"].astype(float) - 50.0) / 50.0
    # fill remaining nans
    d = d.fillna(0.0)
    feat = d[["date", "vol20", "ret_5d", "rsi_c"]].copy()
    return feat

def train_hmm_and_label(
    df: pd.DataFrame,
    n_states: int = 3,
    cov_type: str = "full",
    random_state: int = 42,
    out_csv: Optional[Path] = Path("data/processed/hmm_regimes.csv"),
) -> pd.DataFrame:
    """
    Train Gaussian HMM on prepared features and produce regime labels.

    Returns DataFrame: date, vol20, ret_5d, rsi_c, regime, regime_prob (posterior max)
    """
    if GaussianHMM is None:
        raise RuntimeError("hmmlearn not available in environment")

    feat = _prepare_hmm_features(df)
    X = feat[["vol20", "ret_5d", "rsi_c"]].to_numpy()

    # guard: scale features to unit variance to help HMM
    with np.errstate(divide="ignore", invalid="ignore"):
        Xz = (X - np.nanmean(X, axis=0)) / (np.nanstd(X, axis=0) + 1e-9)

    model = GaussianHMM(n_components=n_states, covariance_type=cov_type, random_state=random_state, n_iter=200)
    model.fit(Xz)

    # decode (Viterbi)
    regimes = model.predict(Xz)
    # posterior probabilities
    post = model.predict_proba(Xz)
    regime_prob = post.max(axis=1)

    out = feat.copy()
    out["regime"] = regimes
    out["regime_prob"] = regime_prob
    # convert date to day (floor)
    out["date"] = pd.to_datetime(out["date"]).dt.floor("D")
    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_csv, index=False)
    return out
