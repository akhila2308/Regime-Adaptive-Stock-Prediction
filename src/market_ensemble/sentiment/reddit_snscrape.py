import pandas as pd

try:
    import snscrape.modules.reddit as sreddit
except Exception:
    sreddit = None

def fetch_snscrape(query: str, subreddit: str = None, limit: int = 200) -> pd.DataFrame:
    if sreddit is None:
        raise RuntimeError('snscrape not installed')

    q = query if not subreddit else f'subreddit:{subreddit} {query}'
    items = []
    scraper = sreddit.RedditSearchScraper(q)
    for i, post in enumerate(scraper.get_items()):
        if limit and i >= limit:
            break
        items.append({
            'id': getattr(post, 'id', None),
            'title': getattr(post, 'title', None),
            'selftext': getattr(post, 'selfText', None),
            'created': getattr(post, 'date', None),
            'score': getattr(post, 'score', None),
            'subreddit': getattr(post, 'subreddit', None),
        })
    df = pd.DataFrame(items)
    if not df.empty:
        df['created'] = pd.to_datetime(df['created'], errors='coerce')
    return df
