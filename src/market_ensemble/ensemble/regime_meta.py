"""
src/market_ensemble/ensemble/regime_meta.py

Train a per-regime meta-learner (ridge) to blend model predictions.
Saves per-regime meta-models and produces per-date ensemble predictions.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple, Optional
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import RidgeCV, Ridge
from sklearn.model_selection import KFold, cross_val_predict

EPS = 1e-8


def load_preds_and_truth(
    preds_dir: Path,
    divergence_csv: Path,
    required_models: Optional[list] = None,
) -> Tuple[pd.DataFrame, pd.Series, list]:
    """
    Load model predictions and true target series.

    Returns:
      preds_df (DataFrame) - columns = model names, index = 0..n-1
      y (Series) - true values aligned to preds_df
      models (list) - ordered model names
    """
    preds_dir = Path(preds_dir)
    preds_files = sorted([p for p in preds_dir.glob("*.csv") if p.stem != "ensemble_meta_regime" and p.stem != "ensemble_regime"])
    models = [p.stem for p in preds_files]
    # filter by required_models if provided
    if required_models is not None:
        models = [m for m in models if m in required_models]

    # load preds into DataFrame
    preds_df = pd.DataFrame()
    for m in models:
        p = preds_dir / f"{m}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Prediction file missing: {p}")
        # try to read column 'pred', otherwise first column
        dfp = pd.read_csv(p)
        if "pred" in dfp.columns:
            s = dfp["pred"].astype(float).reset_index(drop=True)
        else:
            s = dfp.iloc[:, 0].astype(float).reset_index(drop=True)
        preds_df[m] = s

    # load truth
    df_true = pd.read_csv(divergence_csv)
    if "price" not in df_true.columns:
        # try common alternatives
        possible = [c for c in df_true.columns if c.lower() in ("close", "price", "adj close", "adj_close", "adjclose")]
        if not possible:
            raise ValueError("Could not find 'price' column in divergence CSV")
        truth_col = possible[0]
    else:
        truth_col = "price"
    y = df_true[truth_col].astype(float).reset_index(drop=True)

    # align lengths to minimum
    min_len = min(len(y), preds_df.shape[0])
    preds_df = preds_df.iloc[:min_len].reset_index(drop=True)
    y = y.iloc[:min_len].reset_index(drop=True)

    return preds_df, y, list(preds_df.columns)


def train_regime_meta_learners(
    preds_df: pd.DataFrame,
    y: pd.Series,
    regimes: pd.Series,
    out_dir: Path,
    cv_folds: int = 5,
    alpha_grid: Optional[list] = None,
    min_samples_per_regime: int = 10,
) -> Tuple[Dict[int, dict], pd.DataFrame]:
    """
    Train a Ridge meta-learner per regime.

    - For each regime r:
      * If n_samples >= min_samples_per_regime: produce out-of-fold predictions via KFold CV
        to train final Ridge on full regime data (using alpha chosen by RidgeCV).
      * If n_samples < min_samples_per_regime: fallback to global Ridge trained on all data.
    - Saves models to out_dir/<regime>_meta.pkl and metadata .json

    Returns:
      models_info: dict mapping regime -> {'model_path': str, 'alpha': float, 'n_samples': int}
      oof_df: DataFrame with columns = model names + 'y' + 'regime' + 'meta_oof' (meta out-of-fold preds)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_info = {}
    oof_rows = []

    X_full = preds_df.values
    models = preds_df.columns.tolist()
    df_all = pd.DataFrame(preds_df)
    df_all["y"] = y.values
    df_all["regime"] = regimes.reset_index(drop=True)

    # alpha grid
    if alpha_grid is None:
        alpha_grid = np.logspace(-3, 3, 13).tolist()

    # Global fallback learner (trained on all data) in case regime too small
    global_ridge = RidgeCV(alphas=alpha_grid, store_cv_values=False, cv=KFold(n_splits=min(cv_folds, max(2, len(y)//10)), shuffle=True, random_state=42))
    try:
        global_ridge.fit(preds_df.values, y.values)
        global_alpha = float(global_ridge.alpha_)
        global_model = Ridge(alpha=global_alpha)
        global_model.fit(preds_df.values, y.values)
    except Exception:
        # fallback simple ridge
        global_alpha = 1.0
        global_model = Ridge(alpha=global_alpha)
        global_model.fit(preds_df.values, y.values)

    unique_regimes = sorted(df_all["regime"].unique())

    for r in unique_regimes:
        sub = df_all[df_all["regime"] == r].reset_index(drop=True)
        n = len(sub)
        info = {"n_samples": int(n)}
        Xr = sub[models].values
        yr = sub["y"].values

        if n >= min_samples_per_regime and n >= 2:
            # do KFold OOF within regime to get out-of-fold predictions
            k = min(cv_folds, max(2, n // 5))
            kf = KFold(n_splits=k, shuffle=True, random_state=42)
            # pick alpha by RidgeCV on this regime
            try:
                ridgecv = RidgeCV(alphas=alpha_grid, cv=kf)
                ridgecv.fit(Xr, yr)
                alpha = float(ridgecv.alpha_)
            except Exception:
                alpha = float(global_alpha)

            # generate oof preds
            try:
                oof = cross_val_predict(Ridge(alpha=alpha), Xr, yr, cv=kf, n_jobs=1)
            except Exception:
                # fallback: train on full and predict (not ideal but safe)
                m_tmp = Ridge(alpha=alpha)
                m_tmp.fit(Xr, yr)
                oof = m_tmp.predict(Xr)

            # fit final model on full regime
            final = Ridge(alpha=alpha)
            final.fit(Xr, yr)
            model_path = out_dir / f"regime_{r}_meta.pkl"
            joblib.dump(final, model_path)

            info.update({"alpha": float(alpha), "model_path": str(model_path)})
            # store OOF rows
            for i in range(n):
                row = {m: float(sub.loc[i, m]) for m in models}
                row.update({"y": float(sub.loc[i, "y"]), "regime": int(r), "meta_oof": float(oof[i])})
                oof_rows.append(row)
        else:
            # regime too small: use global model predictions as OOF
            pred = global_model.predict(Xr)
            model_path = out_dir / f"regime_{r}_meta_fallback_global.pkl"
            joblib.dump(global_model, model_path)
            info.update({"alpha": float(global_alpha), "model_path": str(model_path), "fallback_global": True})
            for i in range(n):
                row = {m: float(sub.loc[i, m]) for m in models}
                row.update({"y": float(sub.loc[i, "y"]), "regime": int(r), "meta_oof": float(pred[i])})
                oof_rows.append(row)

        models_info[int(r)] = info

    oof_df = pd.DataFrame(oof_rows)
    oof_df = oof_df[models + ["y", "regime", "meta_oof"]]

    # Save metadata
    meta_json = out_dir / "models_info.json"
    with open(meta_json, "w", encoding="utf-8") as fh:
        json.dump(models_info, fh, indent=2)

    return models_info, oof_df


def apply_regime_meta(
    preds_df: pd.DataFrame,
    regimes: pd.Series,
    models_dir: Path,
) -> pd.Series:
    """
    Apply saved per-regime meta models to produce per-date ensemble predictions.

    - models_dir should contain files 'regime_<r>_meta.pkl' or fallback variant.
    - If a regime's model missing, falls back to uniform average.
    """
    models_dir = Path(models_dir)
    models = preds_df.columns.tolist()
    n = len(preds_df)
    ens = np.zeros(n, dtype=float)

    # Try to load models_info if present
    info_path = models_dir / "models_info.json"
    models_info = {}
    if info_path.exists():
        models_info = json.loads(info_path.read_text(encoding="utf-8"))

    for i in range(n):
        r = int(regimes.reset_index(drop=True).iloc[i])
        row = preds_df.iloc[i].values.astype(float).reshape(1, -1)
        # try to find model file
        model_path1 = models_dir / f"regime_{r}_meta.pkl"
        model_path2 = models_dir / f"regime_{r}_meta_fallback_global.pkl"
        if model_path1.exists():
            m = joblib.load(model_path1)
            ens[i] = float(m.predict(row)[0])
        elif model_path2.exists():
            m = joblib.load(model_path2)
            ens[i] = float(m.predict(row)[0])
        else:
            # fallback to simple weighted average by inverse-error weights if available
            # else uniform average
            if info_path.exists() and str(r) in models_info:
                # try to use ridge fallback
                try:
                    alpha = models_info[str(r)].get("alpha", 1.0)
                    tmp = Ridge(alpha=float(alpha))
                    tmp.fit(preds_df.values, np.zeros(preds_df.shape[0]))  # dummy fit to keep shape, then predict
                    ens[i] = float(np.mean(row))
                except Exception:
                    ens[i] = float(np.mean(row))
            else:
                ens[i] = float(np.mean(row))

    return pd.Series(ens, name="pred")
