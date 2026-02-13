# scripts/align_and_compute_regime_weights.py
"""
Align model predictions, true series, and HMM regimes to a common trailing window,
then call compute_regime_errors_and_weights() from the project to produce regime weights.

Run from project root (venv active):
    python scripts/align_and_compute_regime_weights.py
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np
import logging

PROJECT_ROOT = Path(".").resolve()
PRED_DIR = PROJECT_ROOT / "data" / "models" / "preds"
TRUE_PATH = PROJECT_ROOT / "data" / "processed" / "divergence_features.csv"
HMM_CSV = PROJECT_ROOT / "data" / "processed" / "hmm_regimes.csv"

logging.basicConfig(level=logging.INFO, format="[INFO] %(message)s")

# import function from your package
from market_ensemble.ensemble.regime_weights import compute_regime_errors_and_weights

def load_preds(pred_dir: Path):
    preds = {}
    for p in sorted(pred_dir.glob("*.csv")):
        name = p.stem
        try:
            df = pd.read_csv(p)
            if "pred" in df.columns:
                arr = df["pred"].values
            else:
                # pick first numeric column
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                if len(numeric_cols) == 0:
                    raise ValueError(f"No numeric column in {p}")
                arr = df[numeric_cols[0]].values
            preds[name] = arr
            logging.info(f"Loaded pred '{name}' len={len(arr)} from {p}")
        except Exception as e:
            logging.warning(f"Failed loading {p}: {e}")
    return preds

def load_hmm(hmm_csv: Path):
    if not hmm_csv.exists():
        logging.warning(f"HMM CSV not found: {hmm_csv}")
        return None
    df = pd.read_csv(hmm_csv)
    logging.info(f"Loaded HMM CSV {hmm_csv} rows={len(df)}")
    return df

def main():
    # basic checks
    if not PRED_DIR.exists():
        raise SystemExit(f"Pred dir not found: {PRED_DIR}")
    if not TRUE_PATH.exists():
        raise SystemExit(f"True series not found: {TRUE_PATH}")

    # read truth
    true_df = pd.read_csv(TRUE_PATH)
    if "price" in true_df.columns:
        true_series = true_df["price"].values
    elif "Close" in true_df.columns:
        true_series = true_df["Close"].values
    else:
        numeric_cols = true_df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            raise SystemExit("No numeric column found in divergence_features.csv")
        true_series = true_df[numeric_cols[0]].values
    logging.info(f"Loaded true series len={len(true_series)} from {TRUE_PATH}")

    preds = load_preds(PRED_DIR)
    if not preds:
        raise SystemExit("No prediction CSVs found in data/models/preds")

    hmm_df = load_hmm(HMM_CSV)
    hmm_len = len(hmm_df) if hmm_df is not None else None

    # compute common length across truth, preds, and hmm (if present)
    lengths = [len(true_series)] + [len(a) for a in preds.values()]
    if hmm_len is not None:
        lengths.append(hmm_len)
    n_common = min(lengths)
    logging.info(f"Common length computed: {n_common} (min of {lengths})")

    if n_common <= 0:
        raise SystemExit("Computed common length <= 0 — aborting")

    # Trim truth (tail)
    true_trim = true_series[-n_common:]
    logging.info(f"Trimmed true series to last {n_common} rows (from {len(true_series)})")

    # prepare temp dir for aligned preds
    tmp_pred_dir = PRED_DIR.parent / "preds_aligned_tmp"
    tmp_pred_dir.mkdir(parents=True, exist_ok=True)

    # align and write preds
    for name, arr in preds.items():
        if len(arr) == n_common:
            aligned = arr
        elif len(arr) > n_common:
            aligned = arr[-n_common:]
            logging.info(f"Trimmed pred '{name}' from {len(arr)} to {len(aligned)} (tail alignment)")
        else:
            # shorter than n_common — right-align into tail (prefix NaN)
            aligned = np.full(n_common, np.nan, dtype=float)
            aligned[-len(arr):] = arr
            logging.warning(f"Pred '{name}' shorter than common length: filled with NaN prefix")
        outp = tmp_pred_dir / f"{name}.csv"
        pd.DataFrame({"pred": aligned}).to_csv(outp, index=False)
        logging.info(f"Wrote aligned pred {outp} len={len(aligned)}")

    # align and write HMM CSV (if present)
    if hmm_df is not None:
        # take tail n_common rows
        hmm_aligned = hmm_df.iloc[-n_common:].reset_index(drop=True)
        hmm_out = PROJECT_ROOT / "data" / "processed" / "hmm_regimes_aligned_tmp.csv"
        hmm_aligned.to_csv(hmm_out, index=False)
        logging.info(f"Wrote aligned HMM CSV -> {hmm_out} len={len(hmm_aligned)}")
        hmm_arg = str(hmm_out)
    else:
        hmm_arg = str(HMM_CSV)  # pass original path; function may fail if required

    # call compute_regime_errors_and_weights with aligned preds and trimmed truth
    logging.info("Calling compute_regime_errors_and_weights(...) with aligned preds and trimmed truth.")
    compute_regime_errors_and_weights(str(tmp_pred_dir), true_trim, hmm_arg, weight_method="inv_mse")
    logging.info("Done. Check data/processed/regime_model_weights.csv and regime_model_weights_date_map.csv")

if __name__ == "__main__":
    main()
