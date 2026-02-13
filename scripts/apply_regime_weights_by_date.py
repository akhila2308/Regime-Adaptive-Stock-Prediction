#!/usr/bin/env python3
"""
Ensemble by merging predictions on 'date' and applying per-date regime weights.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from math import sqrt

PRED_DIR = Path("data/models/preds")
WEIGHTS_DATE_MAP = Path("data/processed/regime_model_weights_date_map.csv")
DIV = Path("data/processed/divergence_features.csv")
OUT_ENSEMBLE = PRED_DIR / "ensemble_regime.csv"
OUT_EVAL = Path("data/processed/ensemble_evaluation.csv")

def rmse(a,b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.sqrt(np.mean((a-b)**2))

# load truth with dates
truth = pd.read_csv(DIV, parse_dates=["date"])
truth["date"] = truth["date"].dt.floor("D")

# load model preds (expect date,ticker,pred)
pred_files = sorted([p for p in PRED_DIR.glob("*.csv") if p.stem not in {"ensemble_regime","ensemble_regime_raw"}])
pred_dfs = []
for p in pred_files:
    tmp = pd.read_csv(p, parse_dates=["date"])
    if "pred" not in tmp.columns:
        tmp["pred"] = tmp.iloc[:, -1]  # assume last column
    tmp = tmp[["date", "pred"]].rename(columns={"pred": p.stem})
    tmp["date"] = tmp["date"].dt.floor("D")
    pred_dfs.append(tmp)

# merge all preds on date
if not pred_dfs:
    raise RuntimeError("No prediction files found")
merged = pred_dfs[0]
for dfm in pred_dfs[1:]:
    merged = merged.merge(dfm, on="date", how="outer")

# merge truth to have y
df = truth[["date","price"]].merge(merged, on="date", how="left").sort_values("date").reset_index(drop=True)

# load weights map keyed by date
wmap = pd.read_csv(WEIGHTS_DATE_MAP, parse_dates=["date"])
wmap["date"] = wmap["date"].dt.floor("D")
pivot = wmap.pivot_table(index="date", columns="model", values="weight", aggfunc="first").fillna(0.0)

# align pivot columns to model names
model_cols = [p.stem for p in pred_files]
pivot = pivot.reindex(columns=model_cols, fill_value=0.0).reset_index()

# join weights into df by date
df = df.merge(pivot, on="date", how="left", suffixes=("","_w"))

# fill missing weights with uniform
for m in model_cols:
    if m not in df.columns:
        df[m] = np.nan
weight_cols = [c for c in model_cols]
# for dates missing weights fill with uniform
df[weight_cols] = df[weight_cols].fillna(0.0)
row_sums = df[weight_cols].sum(axis=1)
zero_mask = row_sums == 0
if zero_mask.any():
    df.loc[zero_mask, weight_cols] = 1.0 / len(weight_cols)
row_sums = df[weight_cols].sum(axis=1)
df[weight_cols] = df[weight_cols].div(row_sums, axis=0)

# compute ensemble only for rows where at least one pred present (and truth present)
pred_matrix = df[model_cols].to_numpy(dtype=float)
weight_matrix = df[weight_cols].to_numpy(dtype=float)
ensemble = np.nansum(pred_matrix * weight_matrix, axis=1)

# create final DF and drop rows with NaN pred or NaN price
out_df = pd.DataFrame({"date": df["date"].dt.strftime("%Y-%m-%d"), "pred": ensemble})
final = pd.concat([df[["date","price"]].reset_index(drop=True), out_df["pred"]], axis=1)
valid = final.dropna(subset=["pred","price"]).reset_index(drop=True)

# Save ensemble (aligned by date) and evaluation
PRED_DIR.mkdir(parents=True, exist_ok=True)
final.to_csv(PRED_DIR / "ensemble_regime_raw.csv", index=False)
valid[["date","pred"]].to_csv(OUT_ENSEMBLE, index=False)

# eval
results = []
for m in model_cols:
    if m in df.columns:
        valid_mask = df["price"].notna() & df[m].notna()
        if valid_mask.any():
            results.append({"model": m, "rmse": rmse(df.loc[valid_mask, "price"], df.loc[valid_mask, m])})
results.append({"model":"ensemble_regime", "rmse": rmse(valid["price"], valid["pred"])})

pd.DataFrame(results).sort_values("rmse").to_csv(OUT_EVAL, index=False)
print("Saved ensemble:", OUT_ENSEMBLE)
print("Saved eval:", OUT_EVAL)
print("Top rows:\n", pd.read_csv(OUT_EVAL).head().to_string(index=False))
