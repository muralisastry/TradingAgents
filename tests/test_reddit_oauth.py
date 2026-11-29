"""Tests for the Reddit OAuth path: app-only token, JSON search, and fallbacks."""

from __future__ import annotations

import base64
import io
import json
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from tradingagents.dataflows.vendors import reddit

CREDS = ("cid", "s3cret")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT"):
        monkeypatch.delenv(name, raising=False)
    reddit._token_cache.clear()
    yield
    reddit._token_cache.clear()


class _Resp:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, size=-1):
        return self._data if size is None or size < 0 else self._data[:size]


def _token(tok="T1", expires_in=3600):
    return _Resp({"access_token": tok, "token_type": "bearer", "expires_in": expires_in})


def _listing(*posts):
    return _Resp({"data": {"children": [{"kind": "t3", "data": p} for p in posts]}})


def _post(title="NVDA pops", sub="stocks", score=42, comments=7, created=1779287400.0, body="great quarter"):
    return {"title": title, "subreddit": sub, "score": score, "num_comments": comments,
            "created_utc": created, "selftext": body}


def _http_error(code, headers=None):
    return HTTPError("https://oauth.reddit.com/x", code, "err", headers or {}, io.BytesIO(b""))


@pytest.mark.unit
class TestCredentials:
    def test_both_needed(self, monkeypatch):
        monkeypatch.setenv("REDDIT_CLIENT_ID", "cid")
        assert reddit._oauth_credentials() is None
        monkeypatch.setenv("REDDIT_CLIENT_SECRET", "  ")
        assert reddit._oauth_credentials() is None
        monkeypatch.setenv("REDDIT_CLIENT_SECRET", "s3cret")
        assert reddit._oauth_credentials() == CREDS

    def test_with_credentials_rss_is_not_used(self, monkeypatch):
        monkeypatch.setenv("REDDIT_CLIENT_ID", "cid")
        monkeypatch.setenv("REDDIT_CLIENT_SECRET", "s3cret")
        with patch.object(reddit, "_fetch_subreddit_oauth", return_value=[]) as api, \
             patch.object(reddit, "_fetch_subreddit_rss") as rss:
            reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"))
        rss.assert_not_called()
        assert api.call_args.args[:4] == ("NVDA", "a+b", reddit._FEED_PAGE, 10.0)
        assert api.call_args.args[4] == CREDS

    def test_without_credentials_rss_is_used(self):
        with patch.object(reddit, "_fetch_subreddit_oauth") as api, \
             patch.object(reddit, "_fetch_subreddit_rss", return_value=[]) as rss:
            reddit.fetch_reddit_posts("NVDA", subreddits=("a",))
        api.assert_not_called()
        rss.assert_called_once()


@pytest.mark.unit
class TestToken:
    def test_secret_goes_in_basic_auth_never_the_url(self):
        with patch.object(reddit, "urlopen", return_value=_token()) as op:
            assert reddit._access_token(CREDS, 5) == "T1"
        req = op.call_args.args[0]
        assert "s3cret" not in req.full_url
        assert req.get_header("Authorization") == "Basic " + base64.b64encode(b"cid:s3cret").decode()
        assert req.data == b"grant_type=client_credentials"
        assert req.get_method() == "POST"

    def test_token_is_cached_until_near_expiry(self):
        with patch.object(reddit, "urlopen", side_effect=[_token("T1"), _token("T2")]) as op:
            assert reddit._access_token(CREDS, 5) == "T1"
            assert reddit._access_token(CREDS, 5) == "T1"
        assert op.call_count == 1

    def test_token_near_expiry_is_renewed(self):
        with patch.object(reddit, "urlopen", side_effect=[_token("T1", expires_in=30), _token("T2")]):
            assert reddit._access_token(CREDS, 5) == "T1"
            assert reddit._access_token(CREDS, 5) == "T2"

    def test_refused_credentials_return_none(self):
        with patch.object(reddit, "urlopen", side_effect=_http_error(401)):
            assert reddit._access_token(CREDS, 5) is None

    def test_response_without_token_returns_none(self):
        with patch.object(reddit, "urlopen", return_value=_Resp({"error": "invalid_grant"})):
            assert reddit._access_token(CREDS, 5) is None


@pytest.mark.unit
class TestSearch:
    def test_parses_listing_with_counts(self):
        with patch.object(reddit, "urlopen", side_effect=[_token(), _listing(_post())]) as op:
            posts = reddit._fetch_subreddit_oauth("NVDA", "a+b", 100, 5, CREDS)
        search = op.call_args_list[1].args[0]
        assert search.full_url.startswith("https://oauth.reddit.com/r/a+b/search?")
        assert "q=NVDA" in search.full_url and "restrict_sr=on" in search.full_url
        assert search.get_header("Authorization") == "Bearer T1"
        assert posts == [{"title": "NVDA pops", "created_utc": 1779287400.0, "selftext": "great quarter",
                          "subreddit": "stocks", "score": 42, "num_comments": 7, "source": "api"}]

    def test_empty_listing_is_empty_not_failure(self):
        with patch.object(reddit, "urlopen", side_effect=[_token(), _listing()]):
            assert reddit._fetch_subreddit_oauth("NVDA", "a", 100, 5, CREDS) == []

    def test_malformed_listing_is_failure(self):
        with patch.object(reddit, "urlopen", side_effect=[_token(), _Resp({"oops": 1})]):
            assert reddit._fetch_subreddit_oauth("NVDA", "a", 100, 5, CREDS) is None

    def test_no_token_is_failure(self):
        with patch.object(reddit, "urlopen", side_effect=_http_error(401)):
            assert reddit._fetch_subreddit_oauth("NVDA", "a", 100, 5, CREDS) is None

    def test_401_renews_token_and_retries_once(self):
        seq = [_token("T1"), _http_error(401), _token("T2"), _listing(_post())]
        with patch.object(reddit, "urlopen", side_effect=seq) as op:
            posts = reddit._fetch_subreddit_oauth("NVDA", "a", 100, 5, CREDS)
        assert len(posts) == 1
        assert op.call_args_list[3].args[0].get_header("Authorization") == "Bearer T2"

    def test_repeated_401_gives_up(self):
        seq = [_token("T1"), _http_error(401), _token("T2"), _http_error(401)]
        with patch.object(reddit, "urlopen", side_effect=seq):
            assert reddit._fetch_subreddit_oauth("NVDA", "a", 100, 5, CREDS) is None

    def test_429_backs_off_once(self):
        seq = [_token(), _http_error(429, {"Retry-After": "2"}), _listing(_post())]
        with patch.object(reddit, "urlopen", side_effect=seq), \
             patch.object(reddit.time, "sleep") as slept:
            posts = reddit._fetch_subreddit_oauth("NVDA", "a", 100, 5, CREDS)
        slept.assert_called_once_with(2.0)
        assert len(posts) == 1

    def test_non_numeric_counts_are_dropped_not_invented(self):
        bad = _post(score="lots", comments=None)
        with patch.object(reddit, "urlopen", side_effect=[_token(), _listing(bad)]):
            post = reddit._fetch_subreddit_oauth("NVDA", "a", 100, 5, CREDS)[0]
        assert post["score"] is None and post["num_comments"] is None


@pytest.mark.unit
class TestRendering:
    def test_api_posts_show_score_and_comments(self, monkeypatch):
        monkeypatch.setenv("REDDIT_CLIENT_ID", "cid")
        monkeypatch.setenv("REDDIT_CLIENT_SECRET", "s3cret")
        api_post = {"title": "NVDA pops", "created_utc": 1779287400.0, "selftext": "",
                    "subreddit": "stocks", "score": 42, "num_comments": 7, "source": "api"}
        with patch.object(reddit, "_fetch_subreddit_oauth", return_value=[api_post]):
            out = reddit.fetch_reddit_posts("NVDA", subreddits=("stocks",))
        assert "NVDA pops (↑42, 7 comments)" in out

    def test_failed_api_fetch_is_unavailable(self, monkeypatch):
        monkeypatch.setenv("REDDIT_CLIENT_ID", "cid")
        monkeypatch.setenv("REDDIT_CLIENT_SECRET", "s3cret")
        with patch.object(reddit, "_fetch_subreddit_oauth", return_value=None):
            out = reddit.fetch_reddit_posts("NVDA", subreddits=("a",))
        assert "Reddit unavailable" in out
