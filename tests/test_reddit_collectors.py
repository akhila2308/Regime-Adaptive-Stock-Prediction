"""
tests/test_reddit_collectors.py
Simple smoke tests for reddit collectors.

These tests are marked to skip when no network allowed (default).
To run with network tests, set the environment variable:
    RUN_NETWORK_TESTS=1 pytest -q
"""

import os
import pytest
import importlib


def test_modules_import():
    # Ensure modules import without throwing
    import market_ensemble.sentiment.reddit_pushshift as rp
    import market_ensemble.sentiment.reddit_snscrape as rs
    import market_ensemble.sentiment.reddit_orchestrator as ro

    assert rp is not None
    assert rs is not None
    assert ro is not None


@pytest.mark.skipif(os.getenv("RUN_NETWORK_TESTS", "") == "", reason="Network tests disabled")
def test_fetch_smoke_pushshift():
    from market_ensemble.sentiment.reddit_pushshift import fetch_pushshift
    df = fetch_pushshift("AAPL", after="2023-01-01", before="2023-01-10", page_size=50, max_pages=1)
    assert df is not None
    assert df.shape[0] >= 0


@pytest.mark.skipif(os.getenv("RUN_NETWORK_TESTS", "") == "", reason="Network tests disabled")
def test_fetch_smoke_snscrape():
    from market_ensemble.sentiment.reddit_snscrape import fetch_snscrape
    df = fetch_snscrape("AAPL", subreddit="stocks", limit=5)
    assert df is not None
    assert df.shape[0] <= 5
