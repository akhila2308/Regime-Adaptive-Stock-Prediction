import pandas as pd
from pathlib import Path
from typing import Optional
from market_ensemble.sentiment.reddit_pushshift import fetch_pushshift
from market_ensemble.sentiment.reddit_snscrape import fetch_snscrape

def fetch_reddit_posts(
    query: str,
    subreddit: Optional[str] = None,
    after: str = '2010-01-01',
    before: Optional[str] = None,
    hist_pages: int = 1,
    recent_limit: int = 100,
):
    frames = []

    try:
        df_hist = fetch_pushshift(query=query, subreddit=subreddit, after=after, before=before, max_pages=hist_pages)
        if not df_hist.empty:
            frames.append(df_hist)
    except Exception as e:
        print('[WARN] Pushshift failed:', e)

    try:
        df_recent = fetch_snscrape(query=query, subreddit=subreddit, limit=recent_limit)
        if not df_recent.empty:
            frames.append(df_recent)
    except Exception as e:
        print('[WARN] snscrape failed:', e)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True, sort=False)
    if 'created' in df.columns:
        df['created'] = pd.to_datetime(df['created'], errors='coerce')
    df = df[df['created'].notna()].copy()
    if 'id' in df.columns:
        df = df.drop_duplicates(subset=['id'])
    df = df.sort_values('created').reset_index(drop=True)

    out = Path('data/raw/reddit')
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'combined_sample.csv', index=False)
    return df
