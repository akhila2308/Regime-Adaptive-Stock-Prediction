import json
import time
from pathlib import Path
from typing import Optional, List, Dict, Any
import pandas as pd
import requests

PUSHSHIFT_URL = "https://api.pushshift.io/reddit/search/submission/"

def fetch_pushshift(
    query: str,
    subreddit: Optional[str] = None,
    after: str = "2010-01-01",
    before: Optional[str] = None,
    page_size: int = 500,
    max_pages: Optional[int] = 2,
) -> pd.DataFrame:
    params = {"q": query, "size": page_size, "after": after}
    if before:
        params["before"] = before
    if subreddit:
        params["subreddit"] = subreddit

    all_items: List[Dict[str, Any]] = []
    page = 0

    while True:
        resp = requests.get(PUSHSHIFT_URL, params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data", [])

        if not data:
            break

        all_items.extend(data)
        page += 1
        if max_pages and page >= max_pages:
            break

        last_ts = data[-1].get("created_utc")
        if last_ts is None:
            break
        params["after"] = int(last_ts)
        time.sleep(1.0)

    if not all_items:
        return pd.DataFrame()

    df = pd.json_normalize(all_items)
    if "created_utc" in df.columns:
        df["created"] = pd.to_datetime(df["created_utc"], unit="s", errors="coerce")
    else:
        df["created"] = pd.NaT
    keep = ["id", "title", "selftext", "score", "created", "subreddit"]
    cols = [c for c in keep if c in df.columns]
    df = df[cols].copy()
    return df
