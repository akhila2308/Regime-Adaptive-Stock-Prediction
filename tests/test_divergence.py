import pandas as pd
import numpy as np
from pathlib import Path
from market_ensemble.features.divergence import compute_technical_indicators, normalize_series, align_and_compute_divergence

def test_compute_technical_indicators_small():
    dates = pd.date_range("2025-12-01", periods=10, freq="D")
    price = 100 + np.arange(10).astype(float)
    df = pd.DataFrame({"Date": dates, "Adj Close": price})
    out = compute_technical_indicators(df)
    assert "ret_1d" in out.columns
    assert len(out) == 10

def test_normalize_constant():
    s = pd.Series([5.0, 5.0, 5.0])
    n = normalize_series(s)
    assert (n == 0.0).all()

def test_align_and_compute_divergence(tmp_path: Path):
    # price
    dates = pd.date_range("2025-12-01", periods=3, freq="D")
    price_df = pd.DataFrame({"Date": dates, "Adj Close": [100, 102, 101]})
    # sentiment aggregated (one per day)
    sent_df = pd.DataFrame({
        "time_bucket": dates,
        "n_posts": [1,2,1],
        "sent_mean": [0.6, 0.4, 0.8],
        "sent_attention": [0.6, 0.4, 0.8]
    })
    out = align_and_compute_divergence(price_df, sent_df, price_date_col="Date", sent_date_col="time_bucket", score_col="sent_mean", out_csv=tmp_path / "div.csv")
    assert len(out) == 3
    assert "divergence_simple" in out.columns
