"""sentiment_model.py

Improved sentiment scoring: enforces truncation/padding and safer batching.
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging

import pandas as pd

# Lazy import transformers to allow graceful failure
try:
    from transformers import pipeline
except Exception:  # pragma: no cover - environment issues
    pipeline = None

_logger = logging.getLogger(__name__)

def load_sentiment_pipeline(model_name: str = "ProsusAI/finbert", device: int = -1):
    """Load a HuggingFace sentiment-analysis pipeline."""
    if pipeline is None:
        raise RuntimeError("transformers is not installed or failed to import. Install 'transformers' and 'torch'.")
    _logger.info("Loading sentiment pipeline: %s (device=%s)", model_name, device)
    # Use pipeline shorthand; we'll pass truncation at call time
    pipe = pipeline("sentiment-analysis", model=model_name, device=device)
    return pipe

def score_texts_pipeline(texts: List[str], pipe, batch_size: int = 8) -> List[Dict[str, Any]]:
    """Score a list of texts using the provided HF pipeline with truncation and padding.

    Returns list of dicts {'label','score'} in original order.
    """
    results: List[Dict[str, Any]] = []
    n = len(texts)
    for i in range(0, n, batch_size):
        batch = texts[i : i + batch_size]
        try:
            # Important: enforce truncation and max_length to avoid tensor size mismatch
            batch_results = pipe(batch, truncation=True, padding=True, max_length=512)
        except Exception as e:
            _logger.exception("Error scoring batch (will fallback per-item): %s", e)
            # attempt per-item scoring (smaller) before giving up
            for text in batch:
                try:
                    r = pipe(text, truncation=True, padding=True, max_length=512)
                    if isinstance(r, list) and len(r) > 0:
                        rr = r[0]
                    else:
                        rr = {"label": "NEUTRAL", "score": 0.5}
                except Exception:
                    rr = {"label": "NEUTRAL", "score": 0.5}
                lbl = rr.get("label", "")
                sc = float(rr.get("score", 0.5))
                if lbl.upper() in {"POSITIVE","LABEL_2","1"}:
                    norm = "POSITIVE"
                elif lbl.upper() in {"NEGATIVE","LABEL_0","-1","0"}:
                    norm = "NEGATIVE"
                else:
                    norm = "NEUTRAL"
                results.append({"label": norm, "score": sc})
            continue

        # normalize label fields
        for r in batch_results:
            lbl = r.get("label", "")
            sc = float(r.get("score", 0.0))
            if lbl.upper() in {"POSITIVE" "LABEL_2","1"}:
                norm = "POSITIVE"
            elif lbl.upper() in {"NEGATIVE","LABEL_0","-1","0"}:
                norm = "NEGATIVE"
            else:
                norm = "NEUTRAL"
            results.append({"label": norm, "score": sc})
    return results

def _concatenate_text_columns(df: pd.DataFrame, text_cols: List[str]) -> pd.Series:
    def join_row(row):
        parts = []
        for c in text_cols:
            v = row.get(c, "")
            if pd.isna(v):
                continue
            if isinstance(v, (int, float)):
                v = str(v)
            if v is None:
                continue
            s = str(v).strip()
            if s:
                parts.append(s)
        return " \\n ".join(parts) if parts else ""
    return df.apply(join_row, axis=1)

def score_dataframe(
    df: pd.DataFrame,
    text_cols: List[str] = ["title", "selftext"],
    model_name: str = "ProsusAI/finbert",
    device: int = -1,
    batch_size: int = 8,
    out_csv: Optional[Path] = Path("data/processed/reddit_sentiment_finbert.csv"),
) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame")

    text_cols = list(text_cols)
    txt_series = _concatenate_text_columns(df, text_cols)

    pipe = load_sentiment_pipeline(model_name=model_name, device=device)

    _logger.info("Scoring %d texts with model %s (batch_size=%d)", len(txt_series), model_name, batch_size)
    results = score_texts_pipeline(txt_series.tolist(), pipe, batch_size=batch_size)

    out = df.copy().reset_index(drop=True)
    labels = [r["label"] for r in results]
    scores = [r["score"] for r in results]
    out["sentiment_label"] = labels
    out["sentiment_score"] = scores
    out["sentiment_model"] = model_name

    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_csv, index=False)
        _logger.info("Wrote sentiment CSV to %s", out_csv)

    return out
