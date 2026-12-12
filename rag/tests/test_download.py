from __future__ import annotations

import hashlib

import httpx
import pytest

from rag.ingestion.contracts import IngestionError
from rag.ingestion.download import PdfDownloader
from rag.tests.pdf_factory import simple_text_pdf

PDF = simple_text_pdf(["Downloadable content."])


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _downloader(client: httpx.Client, **kwargs) -> PdfDownloader:
    return PdfDownloader(client=client, sleep=lambda _: None, **kwargs)


def test_downloads_pdf_and_computes_hash(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "application/pdf"}, content=PDF
        )

    destination = tmp_path / "paper.pdf"
    result = _downloader(_client(handler)).download(
        "https://arxiv.test/paper", destination
    )
    assert result.path == str(destination)
    assert destination.read_bytes() == PDF
    assert result.content_hash == hashlib.sha256(PDF).hexdigest()
    assert result.size_bytes == len(PDF)
    assert result.content_type == "application/pdf"


def test_permanent_http_error_is_not_retried(tmp_path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404)

    with pytest.raises(IngestionError) as excinfo:
        _downloader(_client(handler)).download(
            "https://arxiv.test/missing", tmp_path / "p.pdf"
        )
    assert excinfo.value.code == "pdf_download_failed"
    assert excinfo.value.retryable is False
    assert calls == 1


def test_transient_error_is_retried(tmp_path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=PDF)

    result = _downloader(_client(handler), max_retries=2).download(
        "https://arxiv.test/paper", tmp_path / "p.pdf"
    )
    assert calls == 2
    assert result.size_bytes == len(PDF)


def test_exhausted_retries_are_retryable(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with pytest.raises(IngestionError) as excinfo:
        _downloader(_client(handler), max_retries=1).download(
            "https://arxiv.test/paper", tmp_path / "p.pdf"
        )
    assert excinfo.value.code == "pdf_download_failed"
    assert excinfo.value.retryable is True


def test_non_pdf_content_is_rejected(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/html"}, content=b"<html>nope</html>"
        )

    with pytest.raises(IngestionError) as excinfo:
        _downloader(_client(handler)).download(
            "https://arxiv.test/paper", tmp_path / "p.pdf"
        )
    assert excinfo.value.code == "invalid_pdf"
    assert not (tmp_path / "p.pdf").exists()


def test_size_limit_is_enforced(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=PDF)

    with pytest.raises(IngestionError) as excinfo:
        _downloader(_client(handler), max_bytes=10).download(
            "https://arxiv.test/paper", tmp_path / "p.pdf"
        )
    assert excinfo.value.code == "pdf_too_large"
    assert not (tmp_path / "p.pdf").exists()


def test_timeouts_exhaust_retries(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(IngestionError) as excinfo:
        _downloader(_client(handler), max_retries=1).download(
            "https://arxiv.test/paper", tmp_path / "p.pdf"
        )
    assert excinfo.value.code == "pdf_download_failed"
    assert excinfo.value.retryable is True


def test_non_http_urls_are_rejected(tmp_path) -> None:
    downloader = PdfDownloader(client=_client(lambda request: httpx.Response(200)))
    for url in ("file:///tmp/paper.pdf", "ftp://arxiv.test/paper.pdf", "paper.pdf"):
        with pytest.raises(IngestionError) as excinfo:
            downloader.download(url, tmp_path / "paper.pdf")
        assert excinfo.value.code == "invalid_pdf_url"
    assert not (tmp_path / "paper.pdf").exists()


def test_check_callback_aborts_download_and_cleans_up(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=PDF)

    calls = 0

    def check() -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise IngestionError(
                "Ingestion was cancelled.",
                code="ingestion_cancelled",
                retryable=True,
            )

    with pytest.raises(IngestionError) as excinfo:
        _downloader(_client(handler)).download(
            "https://arxiv.test/paper", tmp_path / "paper.pdf", check=check
        )
    assert excinfo.value.code == "ingestion_cancelled"
    assert list(tmp_path.iterdir()) == []
