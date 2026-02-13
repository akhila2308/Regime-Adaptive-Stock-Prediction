import pandas as pd
import numpy as np
from market_ensemble.regime.hmm_regimes import _prepare_hmm_features, train_hmm_and_label

def test_prepare_hmm_features_small():
    dates = pd.date_range("2025-01-01", periods=10, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "ret_1d": np.random.randn(10) * 0.01,
        "ret_5d": np.random.randn(10) * 0.02,
        "rsi_14": np.random.uniform(30,70,10)
    })
    feat = _prepare_hmm_features(df)
    assert "vol20" in feat.columns
    assert len(feat) == 10

def test_train_hmm_small(tmp_path):
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "ret_1d": np.random.randn(30) * 0.01,
        "ret_5d": np.random.randn(30) * 0.02,
        "rsi_14": np.random.uniform(30,70,30)
    })
    out = train_hmm_and_label(df, n_states=2, out_csv=tmp_path/"hmm.csv")
    assert "regime" in out.columns
    assert len(out) == 30
