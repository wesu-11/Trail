from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rag.ingestion.arxiv import ArxivClient, normalize_external_id, parse_arxiv_feed
from rag.ingestion.contracts import IngestionError

FEED = (Path(__file__).parent / "fixtures" / "arxiv_feed.xml").read_bytes()


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_normalize_external_id() -> None:
    assert normalize_external_id("https://arxiv.org/abs/2401.00001v2") == "2401.00001"
    assert normalize_external_id("2401.00001v3") == "2401.00001"
    assert normalize_external_id("https://arxiv.org/pdf/2401.00001.pdf") == "2401.00001"


def test_parse_feed_extracts_metadata() -> None:
    papers = parse_arxiv_feed(FEED)
    assert len(papers) == 1
    paper = papers[0]
    assert paper.external_id == "2401.00001"
    assert paper.title == "Example Paper Title"
    assert paper.authors == ["First Author", "Second Author"]
    assert paper.pdf_url == "https://arxiv.org/pdf/2401.00001v2"
    assert paper.abstract == "An example abstract about ingestion."
    assert paper.categories == ["cs.CL"]
    assert paper.doi == "10.1000/example"


def test_fetch_metadata_uses_id_list() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.url.params))
        return httpx.Response(200, content=FEED)

    metadata = ArxivClient(client=_client(handler)).fetch_metadata("2401.00001v2")
    assert seen["id_list"] == "2401.00001"
    assert metadata is not None
    assert metadata.pdf_url == "https://arxiv.org/pdf/2401.00001v2"


def test_missing_entry_returns_none() -> None:
    empty = b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=empty)

    assert ArxivClient(client=_client(handler)).fetch_metadata("does-not-exist") is None


def test_server_error_is_retried_then_succeeds() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=FEED)

    client = ArxivClient(client=_client(handler), sleep=lambda _: None)
    assert client.fetch_metadata("2401.00001") is not None
    assert calls == 2


def test_rate_limit_is_reported_as_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    client = ArxivClient(client=_client(handler), max_retries=1, sleep=lambda _: None)
    with pytest.raises(IngestionError) as excinfo:
        client.fetch_metadata("2401.00001")
    assert excinfo.value.code == "rate_limited"
    assert excinfo.value.retryable is True


def test_timeout_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = ArxivClient(client=_client(handler), max_retries=0)
    with pytest.raises(IngestionError) as excinfo:
        client.fetch_metadata("2401.00001")
    assert excinfo.value.code == "arxiv_timeout"


def test_malformed_feed_is_reported_as_ingestion_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<feed><entry>broken")

    with pytest.raises(IngestionError) as excinfo:
        ArxivClient(client=_client(handler)).fetch_metadata("2401.00001")
    assert excinfo.value.code == "arxiv_invalid_response"


def test_retry_after_is_honored_on_rate_limit() -> None:
    sleeps: list[float] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "5"})
        return httpx.Response(200, content=FEED)

    client = ArxivClient(client=_client(handler), sleep=sleeps.append)
    assert client.fetch_metadata("2401.00001") is not None
    assert sleeps == [5.0]


def test_retry_after_cannot_exceed_total_deadline(monkeypatch) -> None:
    clock = {"now": 100.0}
    monkeypatch.setattr("rag.ingestion.arxiv.time.monotonic", lambda: clock["now"])
    sleeps: list[float] = []

    def advance(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "3600"})

    client = ArxivClient(
        client=_client(handler),
        max_retries=3,
        total_timeout_seconds=10.0,
        sleep=advance,
    )
    with pytest.raises(IngestionError) as excinfo:
        client.fetch_metadata("2401.00001")
    assert excinfo.value.code == "rate_limited"
    assert sleeps == [10.0]


def test_later_rate_limit_overrides_earlier_timeout() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(429)

    client = ArxivClient(client=_client(handler), max_retries=1, sleep=lambda _: None)
    with pytest.raises(IngestionError) as excinfo:
        client.fetch_metadata("2401.00001")
    assert excinfo.value.code == "rate_limited"


def test_later_server_error_overrides_earlier_timeout() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(500)

    client = ArxivClient(client=_client(handler), max_retries=1, sleep=lambda _: None)
    with pytest.raises(IngestionError) as excinfo:
        client.fetch_metadata("2401.00001")
    assert excinfo.value.code == "arxiv_unavailable"


def test_later_timeout_overrides_earlier_rate_limit() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429)
        raise httpx.ReadTimeout("timed out", request=request)

    client = ArxivClient(client=_client(handler), max_retries=1, sleep=lambda _: None)
    with pytest.raises(IngestionError) as excinfo:
        client.fetch_metadata("2401.00001")
    assert excinfo.value.code == "arxiv_timeout"
