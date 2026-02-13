import pandas as pd
import numpy as np
from pathlib import Path
from market_ensemble.ensemble.regime_meta import (
    load_preds_and_truth,
    train_regime_meta_learners,
    apply_regime_meta,
)

def test_regime_meta_smoke(tmp_path):
    # synthetic preds: 3 models, 30 samples
    n = 30
    rng = np.random.RandomState(42)
    preds = pd.DataFrame({
        "m1": rng.randn(n) + np.linspace(0, 1, n),
        "m2": rng.randn(n) * 0.5 + np.linspace(0, 1, n) * 0.9,
        "m3": rng.randn(n) * 0.8 + np.linspace(0, 1, n) * 1.1,
    })
    y = pd.Series(np.linspace(0, 1, n) + rng.randn(n) * 0.1)
    regimes = pd.Series([0 if i < 10 else (1 if i < 20 else 2) for i in range(n)])

    out_dir = tmp_path / "models_meta"
    models_info, oof = train_regime_meta_learners(preds, y, regimes, out_dir=out_dir, cv_folds=3, min_samples_per_regime=5)
    assert isinstance(models_info, dict)
    assert "0" in {str(k) for k in models_info.keys()} or 0 in models_info
    # apply
    ens = apply_regime_meta(preds, regimes, models_dir=out_dir)
    assert len(ens) == n
