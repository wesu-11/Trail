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
        # Isolate the backoff curve from arXiv's 3s request policy.
        min_request_interval_seconds=0.0,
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
        "timed out" in message and "attempt 1/3" in message for message in messages
    )


def test_malformed_atom_feed_raises_upstream_error(sleeps):
    handler = _sequence(httpx.Response(200, content=b"<feed><entry>broken"))
    with pytest.raises(UpstreamError) as excinfo:
        _provider(handler).search("x", 1, 0)
    assert excinfo.value.code == "arxiv_invalid_response"
    assert excinfo.value.status_code == 502


def test_huge_retry_after_is_bounded_by_total_deadline(sleeps, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr("app.discovery.time.monotonic", lambda: clock["now"])

    def advance(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    handler = _sequence(
        httpx.Response(429, headers={"Retry-After": "3600"}),
        httpx.Response(429, headers={"Retry-After": "3600"}),
        httpx.Response(429, headers={"Retry-After": "3600"}),
    )
    provider = _provider(handler, total_timeout_seconds=10.0)
    provider._sleep = advance
    with pytest.raises(RateLimitError):
        provider.search("x", 1, 0)
    # The first sleep is capped at the remaining deadline, then time is up.
    assert sleeps == [10.0]
    assert sum(sleeps) <= 10.0


def test_total_deadline_stops_retries_even_when_attempts_remain(sleeps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr("app.discovery.time.monotonic", lambda: clock["now"])

    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        clock["now"] += 6.0
        return httpx.Response(503)

    def advance(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    provider = _provider(handler, max_retries=5, total_timeout_seconds=10.0)
    provider._sleep = advance
    with pytest.raises(UpstreamError):
        provider.search("x", 1, 0)
    assert calls["count"] == 2
    assert sum(sleeps) <= 10.0


def test_close_releases_the_owned_client():
    provider = ArxivDiscoveryProvider("http://arxiv.test/api/query")
    client = provider._get_client()
    assert not client.is_closed
    provider.close()
    assert client.is_closed
    assert provider._owned_client is None


def test_injected_client_is_not_closed_by_the_provider():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    provider = ArxivDiscoveryProvider("http://arxiv.test/api/query", client=client)
    provider.close()
    assert not client.is_closed
    client.close()


def test_app_shutdown_closes_the_discovery_client(settings, db):
    from fastapi.testclient import TestClient

    from app.interfaces import AppServices
    from app.main import create_app
    from app.providers import unavailable_rag_services

    engine, factory = db
    discovery = ArxivDiscoveryProvider("http://arxiv.test/api/query")
    application = create_app(
        settings=settings,
        services=AppServices(discovery=discovery, rag=unavailable_rag_services()),
        session_factory=factory,
    )
    with TestClient(application):
        client = discovery._get_client()
        assert not client.is_closed
    assert client.is_closed


def test_later_rate_limit_overrides_earlier_timeout(sleeps):
    handler = _sequence(
        httpx.ReadTimeout("timeout"),
        httpx.Response(429),
        httpx.Response(429),
    )
    with pytest.raises(RateLimitError):
        _provider(handler).search("x", 1, 0)


def test_later_server_error_overrides_earlier_timeout(sleeps):
    handler = _sequence(
        httpx.ReadTimeout("timeout"),
        httpx.Response(503),
        httpx.Response(503),
    )
    with pytest.raises(UpstreamError) as excinfo:
        _provider(handler).search("x", 1, 0)
    assert excinfo.value.status_code == 502


# -- arXiv request policy (one request per 3 seconds) ----------------------


def _fake_clock(monkeypatch, sleeps):
    state = {"now": 0.0}
    monkeypatch.setattr("app.discovery.time.monotonic", lambda: state["now"])

    def advance(seconds: float) -> None:
        sleeps.append(seconds)
        state["now"] += seconds

    return advance


def test_retries_are_spaced_at_least_three_seconds_apart(sleeps, monkeypatch):
    advance = _fake_clock(monkeypatch, sleeps)
    handler = _sequence(
        httpx.ReadTimeout("timeout"),
        httpx.ReadTimeout("timeout"),
        httpx.Response(200, content=FEED),
    )
    assert _provider(handler, sleep=advance).search("x", 1, 0)
    # Backoff is 1s then 2s, but arXiv's policy floors every retry at 3s.
    assert sleeps == [3.0, 3.0]


def test_short_retry_after_is_raised_to_the_policy_interval(sleeps, monkeypatch):
    advance = _fake_clock(monkeypatch, sleeps)
    handler = _sequence(
        httpx.Response(429, headers={"Retry-After": "1"}),
        httpx.Response(200, content=FEED),
    )
    assert _provider(handler, sleep=advance).search("x", 1, 0)
    assert sleeps == [3.0]


def test_separate_calls_are_spaced_too(sleeps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr("app.discovery.time.monotonic", lambda: clock["now"])

    def advance(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    sleeps.clear()
    provider = _provider(
        lambda request: httpx.Response(200, content=FEED),
        sleep=advance,
    )
    provider.search("first", 1, 0)
    clock["now"] += 1.0  # only one second later
    provider.search("second", 1, 0)
    assert sleeps == [2.0]


def test_deadline_exhaustion_after_server_error_reports_502(sleeps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr("app.discovery.time.monotonic", lambda: clock["now"])

    def advance(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    provider = _provider(
        lambda request: httpx.Response(503, headers={"Retry-After": "3600"}),
        total_timeout_seconds=10.0,
        sleep=advance,
    )
    # The last real outcome was a 503, so the failure must not be reported as
    # a timeout just because the retry wait consumed the deadline.
    with pytest.raises(UpstreamError) as excinfo:
        provider.search("x", 1, 0)
    assert excinfo.value.status_code == 502


def test_deadline_exhaustion_after_rate_limit_reports_429(sleeps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr("app.discovery.time.monotonic", lambda: clock["now"])

    def advance(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    provider = _provider(
        lambda request: httpx.Response(429, headers={"Retry-After": "3600"}),
        total_timeout_seconds=10.0,
        sleep=advance,
    )
    with pytest.raises(RateLimitError):
        provider.search("x", 1, 0)


def test_owned_client_uses_a_single_connection():
    provider = ArxivDiscoveryProvider("http://arxiv.test/api/query")
    try:
        pool = provider._get_client()._transport._pool
        assert pool._max_connections == 1
        assert pool._max_keepalive_connections == 1
    finally:
        provider.close()
