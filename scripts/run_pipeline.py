#!/usr/bin/env python3
"""
Run the full pipeline (download/prepare -> model preds -> compute weights -> ensemble -> evaluate).

Usage:
    python scripts/run_pipeline.py
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    # If your predict_* scripts train+predict already, call them:
    "scripts/predict_arima_with_dates.py",
    "scripts/predict_lightgbm_with_dates.py",
    "scripts/predict_rf_with_dates.py",
    "scripts/predict_xgboost_with_dates.py",
    "scripts/predict_lstm_with_dates.py",
    # Add any other prediction scripts you want automatically run
    # For reddit/twitter/etc data collection you could add their scripts here as well.
    # Weight computation and ensemble:
    "scripts/align_and_compute_regime_weights.py",
    "scripts/apply_regime_weights_by_date.py",
    # Optional: verify
    "scripts/verify_predictions_dates.py",
]

ROOT = Path(__file__).resolve().parents[1]

def run(cmd):
    print(f"\n>>> RUN: {cmd}")
    r = subprocess.run([sys.executable, cmd], shell=False)
    if r.returncode != 0:
        raise SystemExit(f"Command failed: {cmd} (exit {r.returncode})")

def main():
    for s in SCRIPTS:
        script_path = ROOT / s
        if not script_path.exists():
            print(f"[SKIP] missing: {script_path}")
            continue
        run(str(script_path))

    print("\nPIPELINE FINISHED. Check data/models/preds and data/processed for outputs.")

if __name__ == "__main__":
    main()
