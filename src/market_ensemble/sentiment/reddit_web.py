import requests
import pandas as pd
from time import sleep

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)"

def fetch_reddit_web(query, subreddit="stocks", limit=100):
    '''
    Fetch recent posts from subreddit search.json (no API key).

    Returns a DataFrame with: id, title, selftext, created_utc, score, subreddit.
    '''
    base = f"https://www.reddit.com/r/{subreddit}/search.json"
    params = {
        "q": query,
        "restrict_sr": "on",
        "limit": 100,
        "sort": "new"
    }
    headers = {"User-Agent": USER_AGENT}

    posts = []
    after = None

    while len(posts) < limit:
        if after:
            params["after"] = after

        try:
            resp = requests.get(base, headers=headers, params=params, timeout=15)
        except Exception as e:
            print("[ERROR] Request failed:", e)
            break

        if resp.status_code == 429:
            print("[WARN] Rate-limited (429). Retrying...")
            sleep(2)
            continue

        if resp.status_code != 200:
            print(f"[WARN] Reddit returned status: {resp.status_code}")
            break

        data = resp.json().get("data", {})
        children = data.get("children", [])
        if not children:
            break

        for c in children:
            d = c.get("data", {})
            posts.append({
                "id": d.get("id"),
                "title": d.get("title"),
                "selftext": d.get("selftext"),
                "created_utc": d.get("created_utc"),
                "score": d.get("score"),
                "subreddit": d.get("subreddit")
            })
            if len(posts) >= limit:
                break

        after = data.get("after")
        if not after:
            break

        sleep(1.0)

    df = pd.DataFrame(posts)
    if not df.empty:
        df["created_utc"] = pd.to_datetime(df["created_utc"], unit="s", errors="coerce")
    return df
