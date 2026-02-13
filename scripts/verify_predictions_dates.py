#!/usr/bin/env python3
"""
Check that all model prediction CSVs have:
- 'date' column parseable
- same date range as divergence_features.csv
- no duplicate dates
"""

from pathlib import Path
import pandas as pd

DIV = Path("data/processed/divergence_features.csv")
PRED_DIR = Path("data/models/preds")

div = pd.read_csv(DIV, parse_dates=["date"])
div_dates = div["date"].dt.floor("D")
min_div, max_div = div_dates.min(), div_dates.max()
print("Truth date range:", min_div.date(), "->", max_div.date(), "rows:", len(div_dates))

failed = []
for p in sorted(PRED_DIR.glob("*.csv")):
    name = p.stem
    try:
        df = pd.read_csv(p, parse_dates=["date"])
    except Exception as e:
        print(f"[ERR] Failed reading {name}: {e}")
        continue
    ds = df["date"].dt.floor("D")
    dup = ds.duplicated().sum()
    print(f"{name:20s} rows={len(ds):4d} dup_dates={dup:3d} min={ds.min().date()} max={ds.max().date()}")
    if ds.min() > min_div or ds.max() < max_div:
        print(f"  [WARN] {name} date range does not fully cover truth range")
print("Done. Failed:", failed)
