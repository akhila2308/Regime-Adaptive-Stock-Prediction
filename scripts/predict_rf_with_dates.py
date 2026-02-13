#!/usr/bin/env python3
"""
RandomForest prediction wrapper
"""

from pathlib import Path
import pandas as pd
import numpy as np

try:
    from market_ensemble.models.tree_models import predict_rf  # adapt
except Exception:
    predict_rf = None

DIV = Path("data/processed/divergence_features.csv")
OUT = Path("data/models/preds/rf.csv")
TICKER = "AAPL"

def main():
    df_dates = pd.read_csv(DIV, parse_dates=["date"])
    dates = df_dates["date"].dt.floor("D")

    if predict_rf is not None:
        preds = predict_rf()
    else:
        fallback = Path("data/models/preds/rf.csv")
        if fallback.exists():
            tmp = pd.read_csv(fallback)
            preds = tmp["pred"].to_numpy(dtype=float) if "pred" in tmp.columns else tmp.iloc[:,0].to_numpy(dtype=float)
        else:
            raise RuntimeError("No rf predictor or fallback file found.")

    preds = np.asarray(preds, dtype=float)
    n = len(dates)
    out = np.full(n, np.nan)
    if len(preds) == n:
        out[:] = preds
    elif len(preds) < n:
        out[n - len(preds):] = preds
    else:
        out[:] = preds[-n:]

    pd.DataFrame({"date": dates.dt.strftime("%Y-%m-%d"), "ticker": TICKER, "pred": out}).to_csv(OUT, index=False)
    print("Wrote:", OUT, "rows:", n)

if __name__ == "__main__":
    main()
