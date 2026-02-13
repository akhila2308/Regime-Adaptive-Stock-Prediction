import pandas as pd
import numpy as np
from pathlib import Path
from market_ensemble.sentiment.fusion import baseline_aggregate, hierarchical_attention_aggregate, fuse_time_series

def test_baseline_aggregate_empty():
    out = baseline_aggregate(np.array([]))
    assert out["count"] == 0

def test_baseline_and_attention_small():
    scores = np.array([0.2, 0.8, 0.6])
    conf = np.array([0.9, 0.6, 0.8])
    base = baseline_aggregate(scores, conf)
    assert abs(base["mean"] - scores.mean()) < 1e-6
    att = hierarchical_attention_aggregate(scores, conf, device="cpu")
    assert isinstance(att, float)

def test_fuse_time_series_basic(tmp_path: Path):
    # build a tiny DF with two dates
    rows = []
    rng = pd.date_range("2025-12-01", periods=3, freq="D")
    rows.append({"created_utc": rng[0], "sentiment_score": 0.1})
    rows.append({"created_utc": rng[0], "sentiment_score": 0.9})
    rows.append({"created_utc": rng[1], "sentiment_score": 0.5})
    df = pd.DataFrame(rows)
    out = fuse_time_series(df, time_col="created_utc", score_col="sentiment_score", date_freq="D", out_csv=tmp_path / "agg.csv")
    assert len(out) == 2
    assert "sent_attention" in out.columns
