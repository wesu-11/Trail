"""Regression tests for arXiv discovery timeout/retry handling."""

from __future__ import annotations

import logging

import httpx
import pytest

from app.discovery import ArxivDiscoveryProvider, RateLimitError
from app.errors import UpstreamError, UpstreamTimeoutError

FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <title>Example Paper</title>
    <summary>Abstract.</summary>
    <published>2024-01-01T00:00:00Z</published>
    <author><name>First Author</name></author>
    <link href="http://arxiv.org/abs/2401.00001v1" rel="alternate"/>
    <link title="pdf" href="http://arxiv.org/pdf/2401.00001v1" rel="related"/>
  </entry>
</feed>
"""


@pytest.fixture(autouse=True)
def no_jitter(monkeypatch):
    monkeypatch.setattr("app.discovery.random.uniform", lambda low, high: 0.0)


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr("app.discovery.time.sleep", recorded.append)
    return recorded


def _provider(handler, **kwargs) -> ArxivDiscoveryProvider:
    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    )
    return ArxivDiscoveryProvider(
        "http://arxiv.test/api/query",
        client=client,
        **kwargs,
    )


def _sequence(*outcomes):
    """Return a handler that replays outcomes (exception or httpx.Response)."""

    remaining = list(outcomes)

    def handler(request: httpx.Request) -> httpx.Response:
        outcome = remaining.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return handler


def test_retries_read_timeout_then_succeeds(sleeps):
    handler = _sequence(
        httpx.ReadTimeout("read timed out"),
        httpx.Response(200, content=FEED),
    )
    papers = _provider(handler).search("transformer", limit=1, offset=0)
    assert len(papers) == 1
    assert papers[0].external_id == "2401.00001"
    assert len(sleeps) == 1


def test_backoff_grows_exponentially_and_is_capped(sleeps):
    handler = _sequence(
        httpx.ReadTimeout("timeout"),
        httpx.ReadTimeout("timeout"),
        httpx.ReadTimeout("timeout"),
        httpx.Response(200, content=FEED),
    )
    provider = _provider(
        handler,
        max_retries=3,
        backoff_base_seconds=1.0,
        backoff_max_seconds=3.0,
    )
    provider.search("x", 1, 0)
    # 1s, 2s, then capped at 3s (jitter disabled).
    assert sleeps == [1.0, 2.0, 3.0]


def test_honors_retry_after_on_rate_limit(sleeps):
    handler = _sequence(
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.Response(200, content=FEED),
    )
    papers = _provider(handler).search("x", 1, 0)
    assert len(papers) == 1
    assert sleeps == [7.0]


def test_exhausted_rate_limit_raises_rate_limit_error(sleeps):
    handler = _sequence(
        httpx.Response(429),
        httpx.Response(429),
        httpx.Response(429),
    )
    provider = _provider(handler)
    with pytest.raises(RateLimitError) as excinfo:
        provider.search("x", 1, 0)
    assert excinfo.value.status_code == 429
    assert excinfo.value.code == "rate_limited"
    # No sleep after the final attempt.
    assert len(sleeps) == 2


def test_exhausted_timeouts_raise_upstream_timeout(sleeps):
    handler = _sequence(
        httpx.ReadTimeout("timeout"),
        httpx.ReadTimeout("timeout"),
        httpx.ReadTimeout("timeout"),
    )
    with pytest.raises(UpstreamTimeoutError) as excinfo:
        _provider(handler).search("x", 1, 0)
    assert excinfo.value.status_code == 504
    assert excinfo.value.code == "upstream_timeout"


def test_retries_server_errors_then_succeeds(sleeps):
    handler = _sequence(
        httpx.Response(503),
        httpx.Response(500),
        httpx.Response(200, content=FEED),
    )
    assert _provider(handler).search("x", 1, 0)
    assert len(sleeps) == 2


def test_client_errors_are_not_retried(sleeps):
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(400)

    with pytest.raises(UpstreamError) as excinfo:
        _provider(handler).search("x", 1, 0)
    assert excinfo.value.status_code == 502
    assert calls["count"] == 1
    assert sleeps == []


def test_connection_errors_are_retried(sleeps):
    handler = _sequence(
        httpx.ConnectError("connection refused"),
        httpx.Response(200, content=FEED),
    )
    assert _provider(handler).search("x", 1, 0)
    assert len(sleeps) == 1


def test_sends_descriptive_user_agent_and_accept_header():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=FEED)

    _provider(handler, user_agent="Trail/9.9 (test)").search("x", 1, 0)
    assert seen[0].headers["user-agent"] == "Trail/9.9 (test)"
    assert seen[0].headers["accept"] == "application/atom+xml"


def test_search_parameters_are_normalized():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=FEED)

    _provider(handler).search("  attention   mechanism ", limit=5, offset=10)
    params = dict(seen[0].url.params)
    assert params["search_query"] == "all:attention mechanism"
    assert params["start"] == "10"
    assert params["max_results"] == "5"
    assert params["sortBy"] == "relevance"
    assert params["sortOrder"] == "descending"


def test_get_paper_uses_id_list():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=FEED)

    paper = _provider(handler).get_paper("2401.00001v3")
    assert paper is not None
    assert dict(seen[0].url.params)["id_list"] == "2401.00001"


def test_owned_client_is_reused_and_follows_redirects():
    provider = ArxivDiscoveryProvider(
        "http://arxiv.test/api/query", timeout_seconds=15.0
    )
    try:
        client = provider._get_client()
        assert provider._get_client() is client
        assert client.follow_redirects is True
        timeout = provider._timeout()
        assert timeout.read == 15.0
        assert timeout.connect == 5.0
    finally:
        provider.close()


def test_failures_are_logged_with_attempt_context(caplog, sleeps):
    handler = _sequence(
        httpx.ReadTimeout("timeout"),
        httpx.Response(200, content=FEED),
    )
    with caplog.at_level(logging.WARNING, logger="trail.discovery"):
        _provider(handler).search("x", 1, 0)
    messages = [record.message for record in caplog.records]
    assert any(
        "timed out" in message and "attempt 1/3" in message
        for message in messages
    )
