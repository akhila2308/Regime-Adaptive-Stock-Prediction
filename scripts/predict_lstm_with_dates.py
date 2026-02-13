#!/usr/bin/env python3
"""
Predict (LSTM) and write date-indexed CSV:
date,ticker,pred
"""

from pathlib import Path
import pandas as pd
import numpy as np

# try to import your existing trainer / inference function
try:
    from market_ensemble.models.lstm_trainer import train_and_predict_lstm  # adapt name if different
except Exception:
    train_and_predict_lstm = None

SRC = Path("src")
DIV = Path("data/processed/divergence_features.csv")
OUT = Path("data/models/preds/lstm.csv")
TICKER = "AAPL"

def main():
    df_dates = pd.read_csv(DIV, parse_dates=["date"])
    dates = df_dates["date"].dt.floor("D")

    if train_and_predict_lstm is not None:
        # expected to return a 1D numpy array or list of preds aligned to later rows (may be shorter)
        preds = train_and_predict_lstm()  # adapt args as needed
        preds = np.asarray(preds, dtype=float)
    else:
        # fallback: try existing file without dates
        fallback = Path("data/models/preds/lstm.csv")
        if fallback.exists():
            tmp = pd.read_csv(fallback)
            if "pred" in tmp.columns:
                preds = tmp["pred"].to_numpy(dtype=float)
            else:
                preds = tmp.iloc[:,0].to_numpy(dtype=float)
        else:
            raise RuntimeError("No LSTM prediction function or fallback file found.")

    # If preds shorter (sequence model), place them at the end with NaNs at start
    n = len(dates)
    out = np.full(n, np.nan, dtype=float)
    if len(preds) == n:
        out[:] = preds
    elif len(preds) < n:
        # assume preds are final tail -> align to tail
        out[n - len(preds):] = preds
    else:
        # longer shouldn't happen; trim head
        out[:] = preds[-n:]

    out_df = pd.DataFrame({"date": dates.dt.strftime("%Y-%m-%d"), "ticker": TICKER, "pred": out})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT, index=False)
    print("Wrote:", OUT, "rows:", len(out_df))

if __name__ == "__main__":
    main()
