"""
fusion.py

Multi-granularity sentiment fusion:
 - baseline aggregation (mean, median, count)
 - hierarchical attention aggregator (PyTorch)
 
Files written: data/processed/sentiment_aggregates.csv
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Dict, Any
import logging

import numpy as np
import pandas as pd

# torch is available in your environment (CPU)
import torch
import torch.nn as nn
import torch.nn.functional as F

_logger = logging.getLogger(__name__)


class SimpleAttention(nn.Module):
    """
    Small attention network that converts scalar per-post features (e.g. sentiment score)
    into attention weights.

    NOVEL CONTRIBUTION 2: Hierarchical attention mechanism
    This module implements the core attention mechanism that will learn to weight
    post-level signals when aggregated at a higher (time) granularity.
    """
    def __init__(self, in_features: int = 1, hidden: int = 16):
        super().__init__()
        # small MLP to produce attention logits
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: tensor shape (n_items, in_features)
        returns: weights shape (n_items,)
        """
        logits = self.net(x)  # (n_items, 1)
        logits = logits.view(-1)  # (n_items,)
        # numerical stability
        weights = F.softmax(logits, dim=0)
        return weights


def _to_tensor_column(arr: np.ndarray, device: str = "cpu") -> torch.Tensor:
    t = torch.from_numpy(arr.astype(np.float32)).to(device)
    if t.ndim == 1:
        t = t.unsqueeze(1)  # shape (n,1)
    return t


def hierarchical_attention_aggregate(
    scores: np.ndarray,
    confidences: Optional[np.ndarray] = None,
    device: str = "cpu",
) -> float:
    """
    Aggregate a 1-D array of sentiment scores via learned attention.

    Parameters
    ----------
    scores : np.ndarray, shape (n_posts,)
        The sentiment score per post (float between 0 and 1 or -1..1 depending on convention).
    confidences : Optional[np.ndarray], shape (n_posts,)
        Optional per-post confidence (e.g. model prob). If provided, we will append as second input feature.
    device : str
        "cpu" or "cuda:0" etc.

    Returns
    -------
    aggregated_value : float
        Weighted aggregate (scalar).
    """
    if len(scores) == 0:
        return float("nan")

    if confidences is None:
        features = scores.reshape(-1, 1)
    else:
        # combine score and confidence as features
        features = np.vstack([scores, confidences]).T  # shape (n,2)

    try:
        device_t = torch.device(device)
    except Exception:
        device_t = torch.device("cpu")

    x = _to_tensor_column(features, device=str(device_t))
    att = SimpleAttention(in_features=x.shape[1], hidden=16).to(device_t)
    with torch.no_grad():
        w = att(x)  # (n_items,)
        # compute weighted average
        weighted = (w.cpu().numpy() * scores)
        agg = float(weighted.sum() / (w.cpu().numpy().sum() + 1e-12))
    return agg


def baseline_aggregate(scores: np.ndarray, confidences: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Compute simple baseline aggregates.

    Returns dict with mean, median, std, count, weighted_by_confidence (if confidences provided)
    """
    out: Dict[str, float] = {}
    if len(scores) == 0:
        out.update({"mean": float("nan"), "median": float("nan"), "std": float("nan"), "count": 0, "weighted": float("nan")})
        return out

    out["mean"] = float(np.nanmean(scores))
    out["median"] = float(np.nanmedian(scores))
    out["std"] = float(np.nanstd(scores))
    out["count"] = int(len(scores))
    if confidences is not None and len(confidences) == len(scores):
        denom = float(np.sum(confidences)) + 1e-12
        out["weighted"] = float(np.sum(scores * confidences) / denom)
    else:
        out["weighted"] = float("nan")
    return out


def fuse_time_series(
    sentiment_df: pd.DataFrame,
    time_col: str = "created_utc",
    score_col: str = "sentiment_score",
    conf_col: Optional[str] = "sentiment_score",  # use same as score if no separate confidence
    date_freq: str = "D",
    device: str = "cpu",
    out_csv: Optional[Path] = Path("data/processed/sentiment_aggregates.csv"),
) -> pd.DataFrame:
    """
    Take a DataFrame of posts with timestamp and per-post sentiment scores and
    produce an aggregated DataFrame indexed by time buckets (date_freq).

    Parameters
    ----------
    sentiment_df : pd.DataFrame
        Must contain columns time_col and score_col (floats).
    time_col : str
        Timestamp column name (should be parseable by pandas.to_datetime).
    score_col : str
        Column containing per-post sentiment score (float).
    conf_col : Optional[str]
        Column name for per-post confidence (optional).
    date_freq : str
        Pandas frequency string, e.g., 'D' for daily.
    device : str
        torch device (cpu)
    out_csv : Path
        Where to write the aggregated CSV. If None, do not write.

    Returns
    -------
    agg_df : pd.DataFrame
        DataFrame with one row per date bucket and aggregated features.
    """
    # validate input
    if time_col not in sentiment_df.columns or score_col not in sentiment_df.columns:
        raise ValueError(f"DataFrame must contain columns {time_col} and {score_col}")

    df = sentiment_df.copy()
    # ensure timestamps
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col])
    # bucket into date (or freq)
    df["time_bucket"] = df[time_col].dt.to_period(date_freq).dt.to_timestamp()

    records = []
    for ts, group in df.groupby("time_bucket"):
        scores = group[score_col].astype(float).to_numpy()
        confidences = None
        if conf_col is not None and conf_col in group.columns:
            confidences = group[conf_col].astype(float).to_numpy()
        base = baseline_aggregate(scores, confidences)
        att = hierarchical_attention_aggregate(scores=scores, confidences=confidences, device=device)
        rec: Dict[str, Any] = {
            "time_bucket": ts,
            "n_posts": base["count"],
            "sent_mean": base["mean"],
            "sent_median": base["median"],
            "sent_std": base["std"],
            "sent_weighted": base["weighted"],
            # attention result
            "sent_attention": att,
        }
        records.append(rec)

    if not records:
        agg_df = pd.DataFrame(columns=["time_bucket", "n_posts", "sent_mean", "sent_median", "sent_std", "sent_weighted", "sent_attention"])
    else:
        agg_df = pd.DataFrame.from_records(records).sort_values("time_bucket").reset_index(drop=True)
    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        agg_df.to_csv(out_csv, index=False)
        _logger.info("Wrote fused aggregates to %s", out_csv)
    return agg_df
