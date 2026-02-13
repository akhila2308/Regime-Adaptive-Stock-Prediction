"""
regime_weights.py

Compute per-regime model errors and normalized inverse-error weights.
"""

from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd

EPS = 1e-8

def _read_preds(preds_dir: Path) -> Dict[str, pd.Series]:
    """
    Read all CSVs in preds_dir and return dict model_name -> pandas Series.
    Each CSV is expected to have a column 'pred' and same length / order as true series.
    """
    preds = {}
    preds_dir = Path(preds_dir)
    if not preds_dir.exists():
        raise FileNotFoundError(f"Preds dir not found: {preds_dir}")
    for p in sorted(preds_dir.glob("*.csv")):
        name = p.stem
        df = pd.read_csv(p)
        if "pred" not in df.columns:
            raise ValueError(f"'pred' column missing in {p}")
        preds[name] = pd.Series(df["pred"].values)
    return preds

def compute_regime_errors_and_weights(
    preds_dir: Path,
    true_series: pd.Series,
    hmm_csv: Path,
    weight_method: str = "inv_mse"
) -> pd.DataFrame:
    """
    Compute MSE per model per regime and convert to weights.

    Returns DataFrame with columns: regime, model, mse, weight
    Also returns a per-date weights mapping (DataFrame) saved by runner.
    """
    preds = _read_preds(Path(preds_dir))
    models = list(preds.keys())
    n = len(true_series)
    # basic sanity
    for name, s in preds.items():
        if len(s) != n:
            raise ValueError(f"Length mismatch for model {name}: pred {len(s)} vs true {n}")

    # load regimes
    rdf = pd.read_csv(hmm_csv)
    if "regime" not in rdf.columns:
        raise ValueError("hmm csv missing 'regime' column")
    # assume same ordering/indexing — align by position
    regimes = pd.Series(rdf["regime"].values).astype(int)
    if len(regimes) != n:
        # attempt to align by date if date columns exist in both
        raise ValueError("Length mismatch between regimes and true series; ensure files align")

    rows = []
    unique_regimes = sorted(regimes.unique())
    for reg in unique_regimes:
        idx = regimes == reg
        if idx.sum() == 0:
            continue
        for m in models:
            y_true = true_series[idx].astype(float)
            y_pred = preds[m][idx].astype(float).to_numpy()
            # compute MSE
            mse = float(np.mean((y_true - y_pred) ** 2)) if len(y_true) > 0 else float("nan")
            rows.append({"regime": int(reg), "model": m, "mse": mse})

    df_errors = pd.DataFrame(rows)
    # convert to weights
    weights = []
    for reg in df_errors["regime"].unique():
        sub = df_errors[df_errors["regime"] == reg].copy()
        if weight_method == "inv_mse":
            # avoid division by zero: add EPS
            inv = 1.0 / (sub["mse"].astype(float) + EPS)
            w = inv / inv.sum()
        elif weight_method == "softmax_neg_mse":
            # softmax over negative mse
            vals = -sub["mse"].astype(float)
            ex = np.exp(vals - np.max(vals))
            w = ex / ex.sum()
        else:
            raise ValueError("Unknown weight_method")
        sub = sub.assign(weight=w.values)
        weights.append(sub)
    df_weights = pd.concat(weights, ignore_index=True)
    return df_weights

def build_date_weights_map(df_weights: pd.DataFrame, hmm_csv: Path) -> pd.DataFrame:
    """
    Build a per-date mapping: for each date index and regime, produce a row per model indicating weight.
    Returns DataFrame with columns: date, regime, model, weight
    """
    rdf = pd.read_csv(hmm_csv)
    if "date" in rdf.columns:
        rdf["date"] = pd.to_datetime(rdf["date"])
    regimes = rdf["regime"].astype(int)
    dates = rdf["date"] if "date" in rdf.columns else pd.RangeIndex(start=0, stop=len(regimes))
    rows = []
    for i, reg in enumerate(regimes):
        sub = df_weights[df_weights["regime"] == int(reg)]
        for _, r in sub.iterrows():
            rows.append({
                "index": i,
                "date": dates.iloc[i] if "date" in rdf.columns else None,
                "regime": int(reg),
                "model": r["model"],
                "weight": float(r["weight"])
            })
    return pd.DataFrame(rows)
