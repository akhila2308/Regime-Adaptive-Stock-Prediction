import praw
import pandas as pd
from datetime import datetime

class RedditCollector:
    """
    Collects Reddit posts & comments for stocks using PRAW.
    """

    def __init__(self, client_id: str, client_secret: str, user_agent: str):
        self.reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent
        )

    def fetch_subreddit(self, subreddit="stocks", limit=100):
        posts = []
        for submission in self.reddit.subreddit(subreddit).hot(limit=limit):
            posts.append({
                "id": submission.id,
                "title": submission.title,
                "selftext": submission.selftext,
                "score": submission.score,
                "created": datetime.fromtimestamp(submission.created_utc),
                "num_comments": submission.num_comments
            })
        return pd.DataFrame(posts)

    def search_posts(self, query: str, limit=100):
        posts = []
        for submission in self.reddit.subreddit("all").search(query, limit=limit):
            posts.append({
                "id": submission.id,
                "title": submission.title,
                "selftext": submission.selftext,
                "score": submission.score,
                "created": datetime.fromtimestamp(submission.created_utc),
                "num_comments": submission.num_comments
            })
        return pd.DataFrame(posts)
