# File: scripts/view_aapl.py

import pandas as pd
from pathlib import Path

# Read the CLEANED CSV
p = Path("data/raw/AAPL_clean.csv")

if not p.exists():
    raise SystemExit(f"Cleaned file not found: {p.resolve()}")

# Read with date parsing and Date as index
df = pd.read_csv(p, parse_dates=["Date"], index_col="Date")

print("FIRST 5 ROWS:")
print(df.head().to_string())

print("\nLAST 5 ROWS:")
print(df.tail().to_string())

print("\nTOTAL ROWS:", len(df))
