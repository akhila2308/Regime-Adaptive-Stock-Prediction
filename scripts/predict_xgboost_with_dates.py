#!/usr/bin/env python3
"""
XGBoost prediction wrapper that writes date,ticker,pred
"""

from pathlib import Path
import pandas as pd
import numpy as np

try:
    from market_ensemble.models.tree_models import predict_xgb  # adapt function name
except Exception:
    predict_xgb = None

DIV = Path("data/processed/divergence_features.csv")
OUT = Path("data/models/preds/xgb.csv")
TICKER = "AAPL"

def main():
    df_dates = pd.read_csv(DIV, parse_dates=["date"])
    dates = df_dates["date"].dt.floor("D")

    if predict_xgb is not None:
        preds = predict_xgb()  # adapt args if required
        preds = np.asarray(preds, dtype=float)
    else:
        fallback = Path("data/models/preds/xgb.csv")
        if fallback.exists():
            tmp = pd.read_csv(fallback)
            preds = tmp["pred"].to_numpy(dtype=float) if "pred" in tmp.columns else tmp.iloc[:,0].to_numpy(dtype=float)
        else:
            raise RuntimeError("No xgb predictor or fallback file found.")

    n = len(dates)
    out = np.full(n, np.nan, dtype=float)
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
