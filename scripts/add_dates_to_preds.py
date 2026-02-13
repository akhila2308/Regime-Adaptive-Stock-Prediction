#!/usr/bin/env python3
"""
Add date (and ticker) columns to prediction CSVs that are missing them.

Usage:
  python scripts/add_dates_to_preds.py            # fixes all CSVs in data/models/preds
  python scripts/add_dates_to_preds.py cat xgb    # fix only specified files (stem names)
"""

from pathlib import Path
import pandas as pd
import sys

PRED_DIR = Path("data/models/preds")
DIV_CSV = Path("data/processed/divergence_features.csv")
TICKER_DEFAULT = "AAPL"

def load_dates():
    if not DIV_CSV.exists():
        raise FileNotFoundError(f"Couldn't find truth CSV at {DIV_CSV}")
    df = pd.read_csv(DIV_CSV, parse_dates=["date"])
    # floor to days to match earlier behavior
    dates = df["date"].dt.floor("D").reset_index(drop=True)
    return dates

def fix_file(pred_path: Path, dates_series: pd.Series, ticker=TICKER_DEFAULT):
    name = pred_path.stem
    print(f"[FIX] Processing {pred_path.name}")
    try:
        df = pd.read_csv(pred_path)
    except Exception as e:
        print(f"[ERROR] Could not read {pred_path}: {e}")
        return False

    if "date" in df.columns:
        print(f"[SKIP] {pred_path.name} already has 'date' column.")
        return True

    # try to find prediction column
    pred_col = None
    for c in ["pred", "prediction", "y_pred", "p"]:
        if c in df.columns:
            pred_col = c
            break
    if pred_col is None:
        # fallback: first numeric column
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        if numeric_cols:
            pred_col = numeric_cols[0]
        else:
            # fallback to first column anyway
            pred_col = df.columns[0]

    preds = pd.to_numeric(df[pred_col], errors="coerce").to_numpy()
    n_pred = len(preds)
    n_truth = len(dates_series)

    # create out array of length n_truth filled with NaN
    # use pandas nullable float dtype so pd.NA is accepted
    out = pd.Series([pd.NA] * n_truth, dtype="Float64")

    if n_pred == n_truth:
        out[:] = preds
        used_dates = dates_series
        print(f"[ALIGN] equal lengths ({n_pred}). one-to-one mapping.")
    elif n_pred < n_truth:
        # tail-align: put preds into the last n_pred rows
        out.iloc[n_truth - n_pred : n_truth] = preds
        used_dates = dates_series
        print(f"[ALIGN] preds shorter ({n_pred} < {n_truth}). tail-aligned.")
    else:
        # preds longer than truth: truncate to last n_truth predictions
        out[:] = preds[-n_truth:]
        used_dates = dates_series
        print(f"[ALIGN] preds longer ({n_pred} > {n_truth}). truncated to last {n_truth} rows.")

    # build output df: date, ticker (if not present), pred
    out_df = pd.DataFrame({
        "date": used_dates.dt.strftime("%Y-%m-%d"),
        "ticker": ticker,
        "pred": out
    })

    # Write back (overwrite) — keep same filename
    out_df.to_csv(pred_path, index=False)
    print(f"[WROTE] {pred_path} rows={len(out_df)} (NaNs in pred: {out_df['pred'].isna().sum()})")
    return True

def main(args):
    dates = load_dates()
    if len(args) == 0:
        # fix all csv files in preds dir except hidden or non-csv
        files = sorted([p for p in PRED_DIR.glob("*.csv")])
        # optionally skip any files you *don't* want to touch
    else:
        files = [PRED_DIR / f"{name}.csv" for name in args]

    missing = []
    for p in files:
        if not p.exists():
            print(f"[MISSING] {p} does not exist — skipping.")
            missing.append(p.name)
            continue
        ok = fix_file(p, dates)
        if not ok:
            missing.append(p.name)

    if missing:
        print("[DONE] Completed with some missing/unfixed files:", missing)
    else:
        print("[DONE] All processed successfully.")

if __name__ == "__main__":
    main(sys.argv[1:])
