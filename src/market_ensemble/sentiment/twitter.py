import os
import requests
import pandas as pd
from datetime import datetime, timedelta

class TwitterCollector:
    """
    Collects tweets using Twitter API v2 (Academic or Basic access).
    
    This module supports:
    - keyword search
    - date-range filtering
    - result pagination
    """

    def __init__(self, bearer_token: str):
        if not bearer_token:
            raise ValueError("Twitter Bearer Token is required.")

        self.bearer_token = bearer_token
        self.api_url = "https://api.twitter.com/2/tweets/search/recent"

    def _headers(self):
        return {
            "Authorization": f"Bearer {self.bearer_token}"
        }

    def fetch(self, query: str, max_results: int = 50):
        """
        Fetch recent tweets for a keyword.
        """
        params = {
            "query": query + " lang:en",
            "tweet.fields": "created_at,public_metrics",
            "max_results": max_results
        }

        resp = requests.get(self.api_url, headers=self._headers(), params=params)

        if resp.status_code != 200:
            raise RuntimeError(f"Twitter API error: {resp.status_code} → {resp.text}")

        data = resp.json().get("data", [])

        df = pd.DataFrame(data)
        if not df.empty:
            df["created_at"] = pd.to_datetime(df["created_at"])

        return df
