"""
divergence.py

Compute technical indicators and sentiment-technical divergence features.

Functions:
- compute_technical_indicators(df_price): returns price df with technical cols (returns, rsi)
- normalize_series(s): robust MinMax scaling to [-1,1]
- align_and_compute_divergence(price_df, sentiment_agg_df, date_col='time_bucket'): merges and computes divergence features
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# TA library (thin py wrapper) used for RSI; fallback implemented if not present
try:
    import ta
except Exception:
    ta = None

# NOVEL CONTRIBUTION 3: Sentiment-Technical Divergence Indicators
# We compute: divergence_simple = norm_sentiment - norm_tech_momentum
# and divergence_ratio = (norm_sentiment + 1) / (norm_tech_momentum + 1) - 1 (stable transform)
# These capture sign/direction disagreement and relative magnitude differences.

def compute_technical_indicators(price_df: pd.DataFrame, price_col: str = "Adj Close") -> pd.DataFrame:
    """
    Compute daily returns and RSI(14) for price_df indexed by datetime or with Date column.

    Parameters
    ----------
    price_df : pd.DataFrame
        Must contain price_col and either a Date/index or 'Date' column parseable to datetime.
    price_col : str
        Column name for adjusted close price (default 'Adj Close').

    Returns
    -------
    pd.DataFrame with columns: date (timestamp), price_col, ret_1d, ret_5d, rsi_14
    """
    df = price_df.copy()

    # normalize date index
    if "Date" in df.columns and not np.issubdtype(df["Date"].dtype, np.datetime64):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df.index.name is None or not np.issubdtype(df.index.dtype, np.datetime64):
        # try set index if 'Date' available
        if "Date" in df.columns:
            df = df.set_index("Date")
    df = df.sort_index()

    # ensure price column exists
    if price_col not in df.columns:
        raise ValueError(f"Price column '{price_col}' not found in price DataFrame")

    df_out = pd.DataFrame(index=df.index)
    df_out[price_col] = df[price_col].astype(float)

    # returns
    df_out["ret_1d"] = df_out[price_col].pct_change().fillna(0.0)
    df_out["ret_5d"] = df_out[price_col].pct_change(5).fillna(0.0)

    # RSI: if ta available, use it; otherwise compute simple fallback
    if ta is not None:
        try:
            df_out["rsi_14"] = ta.momentum.rsi(df_out[price_col], window=14).fillna(50.0)
        except Exception:
            df_out["rsi_14"] = _rsi_fallback(df_out[price_col], window=14)
    else:
        df_out["rsi_14"] = _rsi_fallback(df_out[price_col], window=14)

    df_out = df_out.reset_index().rename(columns={df_out.index.name or "index": "date"})
    # ensure date column exists as timestamp
    if "date" not in df_out.columns:
        df_out["date"] = df_out.index
    df_out["date"] = pd.to_datetime(df_out["date"], errors="coerce")
    df_out = df_out.dropna(subset=["date"])
    return df_out


def _rsi_fallback(series: pd.Series, window: int = 14) -> pd.Series:
    """
    Simple RSI fallback implementation (Wilder's smoothing).
    """
    delta = series.diff()
    up = delta.clip(lower=0.0)
    down = -1 * delta.clip(upper=0.0)
    # use exponential smoothing similar to Wilder
    ema_up = up.ewm(alpha=1.0/window, adjust=False).mean()
    ema_down = down.ewm(alpha=1.0/window, adjust=False).mean()
    rs = ema_up / (ema_down + 1e-12)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def normalize_series(s: pd.Series, method: str = "minmax", eps: float = 1e-9) -> pd.Series:
    """
    Normalize series to range [-1, 1] with stable handling.

    method 'minmax' maps min->-1 max->1. If constant series, returns zeros.
    """
    if s.isnull().all():
        return s.fillna(0.0)
    if method == "minmax":
        mn = s.min()
        mx = s.max()
        if abs(mx - mn) < eps:
            return pd.Series(0.0, index=s.index)
        norm = -1.0 + 2.0 * (s - mn) / (mx - mn)
        return norm
    else:
        raise ValueError("Unknown method")


def align_and_compute_divergence(
    price_df: pd.DataFrame,
    sentiment_agg_df: pd.DataFrame,
    price_date_col: str = "date",
    sent_date_col: str = "time_bucket",
    score_col: str = "sent_mean",
    out_csv: Optional[Path] = Path("data/processed/divergence_features.csv"),
) -> pd.DataFrame:
    """
    Align price_daily and sentiment aggregates (both daily) and compute divergence indicators.

    Returns a DataFrame indexed by date with columns:
      - price (Adj Close)
      - ret_1d, ret_5d, rsi_14
      - sent_mean, sent_attention, n_posts
      - norm_sent, norm_momentum, divergence_simple, divergence_ratio
    """
    # compute price technicals
    price_t = compute_technical_indicators(price_df)
    price_t = price_t.rename(columns={"date": "date", "Adj Close": "price"})
    price_t = price_t[["date", "price", "ret_1d", "ret_5d", "rsi_14"]]

    # process sentiment: ensure sent_date is timestamp and choose score column
    sent = sentiment_agg_df.copy()
    sent[sent_date_col] = pd.to_datetime(sent[sent_date_col], errors="coerce")
    sent = sent.rename(columns={sent_date_col: "date"})
    # reduce to date only (floor to day)
    sent["date"] = sent["date"].dt.floor("D")
    # merge on date
    merged = pd.merge(price_t, sent, on="date", how="left", sort=True)

    # fill missing sentiment as neutral and n_posts 0
    if score_col not in merged.columns:
        # support earlier outputs where score_col might be 'sent_mean'
        if "sent_mean" in merged.columns:
            score_col = "sent_mean"
        else:
            merged[score_col] = np.nan
    merged["sent_mean"] = merged.get(score_col).fillna(0.5)  # FinBERT scores ~ [0,1]
    merged["sent_attention"] = merged.get("sent_attention").fillna(merged["sent_mean"])
    merged["n_posts"] = merged.get("n_posts").fillna(0).astype(int)

    # convert sentiment to bipolar polarity [-1,1]: map s in [0,1] -> 2*s-1
    merged["sent_polar"] = 2.0 * merged["sent_mean"].astype(float) - 1.0

    # technical momentum: use 5d returns and normalized RSI: create a tech_momentum score in [-1,1]
    # combine ret_5d (small usually) and inverted RSI (RSI>50 => bullish)
    # Normalize ret_5d by winsorized percentile to avoid outliers
    merged["ret_5d_clip"] = merged["ret_5d"].clip(lower=-0.5, upper=0.5)  # extreme safety
    # normalize ret_5d_clip to [-1,1]
    merged["norm_ret5"] = normalize_series(merged["ret_5d_clip"])
    # convert rsi in [0,100] to [-1,1] with 50->0
    merged["norm_rsi"] = (merged["rsi_14"].astype(float) - 50.0) / 50.0
    # combine into a single tech_momentum as weighted sum
    merged["tech_momentum"] = 0.6 * merged["norm_ret5"].fillna(0.0) + 0.4 * merged["norm_rsi"].fillna(0.0)

    # normalize sentiment polarity to [-1,1] too
    merged["norm_sent"] = normalize_series(merged["sent_polar"])

    # NOVEL CONTRIBUTION 3: divergence indicators
    merged["divergence_simple"] = merged["norm_sent"] - merged["tech_momentum"]
    # stable ratio: (1+norm_sent)/(1+tech) - 1  — shift by +1 to avoid division by zero
    merged["divergence_ratio"] = (1.0 + merged["norm_sent"]) / (1.0 + merged["tech_momentum"] + 1e-12) - 1.0

    # finalize columns
    out_cols = [
        "date", "price", "ret_1d", "ret_5d", "rsi_14",
        "n_posts", "sent_mean", "sent_attention", "norm_sent",
        "norm_ret5", "norm_rsi", "tech_momentum",
        "divergence_simple", "divergence_ratio",
    ]
    out_df = merged[out_cols].copy()
    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_csv, index=False)
    return out_df
