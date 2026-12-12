from __future__ import annotations

import threading
import uuid
from pathlib import Path

import httpx
import pytest

from rag.ingestion.arxiv import ArxivClient
from rag.ingestion.config import IngestionConfig
from rag.ingestion.contracts import IngestionError, IngestionRequest
from rag.ingestion.download import PdfDownloader
from rag.ingestion.pipeline import TrailIngestionPipeline
from rag.tests.pdf_factory import build_pdf, sample_paper_pdf, simple_text_pdf

FEED = (Path(__file__).parent / "fixtures" / "arxiv_feed.xml").read_bytes()
PDF = sample_paper_pdf()


def _request(tmp_path, **overrides) -> IngestionRequest:
    values = {
        "paper_id": uuid.uuid4(),
        "document_id": uuid.uuid4(),
        "external_id": "2401.00001",
        "pdf_url": "https://arxiv.test/pdf/2401.00001",
        "title": "A Study of Trail Ingestion",
        "authors": ["First Author"],
        "data_dir": str(tmp_path),
        "deadline_seconds": 30.0,
    }
    values.update(overrides)
    return IngestionRequest(**values)


def _client(pdf: bytes = PDF, metadata: bytes = FEED) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if "api" in request.url.path:
            return httpx.Response(200, content=metadata)
        if request.url.path.endswith("/missing"):
            return httpx.Response(404)
        return httpx.Response(
            200, headers={"content-type": "application/pdf"}, content=pdf
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def _pipeline(fake_embedder, client, **config) -> TrailIngestionPipeline:
    return TrailIngestionPipeline(
        IngestionConfig(min_body_chars=10, **config),
        embedder=fake_embedder,
        downloader=PdfDownloader(client=client, sleep=lambda _: None),
        arxiv_client=ArxivClient(client=client, sleep=lambda _: None),
    )


def test_end_to_end_ingestion(tmp_path, fake_embedder) -> None:
    result = _pipeline(fake_embedder, _client()).process(_request(tmp_path))
    assert Path(result.storage_path).exists()
    assert Path(result.storage_path).read_bytes() == PDF
    assert len(result.content_hash) == 64
    assert result.chunks
    assert [draft.chunk_index for draft in result.chunks] == list(
        range(len(result.chunks))
    )
    assert all(len(draft.embedding) == 384 for draft in result.chunks)
    assert result.embedding_model == "all-MiniLM-L6-v2"
    assert result.embedding_dim == 384
    assert result.embedding_normalized is True
    assert result.embedding_revision == "test-revision"
    assert result.index_version == fake_embedder.index_version
    assert result.chunking_version == "v1"
    assert result.page_count == 2
    assert len(result.references) == 2
    assert result.parser_name == "pdfplumber"
    assert result.processing_time_ms is not None
    assert result.processing_time_ms >= 0


def test_chunk_metadata_covers_sections_but_not_references(
    tmp_path, fake_embedder
) -> None:
    result = _pipeline(fake_embedder, _client()).process(_request(tmp_path))
    paths = {draft.section_path for draft in result.chunks}
    assert "Abstract" in paths
    assert "2 Method > 2.1 Chunking" in paths
    assert all("References" not in (path or "") for path in paths)
    assert all(draft.page_start in {1, 2} for draft in result.chunks)
    assert all(draft.token_count and draft.token_count > 0 for draft in result.chunks)


def test_resolves_pdf_url_from_arxiv_metadata(tmp_path, fake_embedder) -> None:
    result = _pipeline(fake_embedder, _client()).process(_request(tmp_path, pdf_url=""))
    assert result.chunks


def test_missing_pdf_url_without_arxiv_client(tmp_path, fake_embedder) -> None:
    pipeline = TrailIngestionPipeline(
        IngestionConfig(),
        embedder=fake_embedder,
        downloader=PdfDownloader(client=_client()),
    )
    with pytest.raises(IngestionError) as excinfo:
        pipeline.process(_request(tmp_path, pdf_url=""))
    assert excinfo.value.code == "missing_pdf_url"


def test_cancelled_request_stops_early(tmp_path, fake_embedder) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(IngestionError) as excinfo:
        _pipeline(fake_embedder, _client()).process(
            _request(tmp_path, cancel_event=cancel)
        )
    assert excinfo.value.code == "ingestion_cancelled"
    assert excinfo.value.retryable is True
    assert not list(tmp_path.iterdir())


def test_deadline_is_enforced(tmp_path, fake_embedder) -> None:
    with pytest.raises(IngestionError) as excinfo:
        _pipeline(fake_embedder, _client()).process(
            _request(tmp_path, deadline_seconds=1e-9)
        )
    assert excinfo.value.code == "ingestion_timeout"
    assert excinfo.value.retryable is True


def test_download_failure_propagates(tmp_path, fake_embedder) -> None:
    with pytest.raises(IngestionError) as excinfo:
        _pipeline(fake_embedder, _client()).process(
            _request(tmp_path, pdf_url="https://arxiv.test/missing")
        )
    assert excinfo.value.code == "pdf_download_failed"


def test_no_extractable_text_fails(tmp_path, fake_embedder) -> None:
    empty_pdf = build_pdf([[], []])
    with pytest.raises(IngestionError) as excinfo:
        _pipeline(fake_embedder, _client(pdf=empty_pdf)).process(_request(tmp_path))
    assert excinfo.value.code == "no_extractable_text"


def test_low_extractable_text_fails(tmp_path, fake_embedder) -> None:
    tiny = simple_text_pdf(["Tiny."])
    pipeline = TrailIngestionPipeline(
        IngestionConfig(min_body_chars=500),
        embedder=fake_embedder,
        downloader=PdfDownloader(client=_client(pdf=tiny), sleep=lambda _: None),
    )
    with pytest.raises(IngestionError) as excinfo:
        pipeline.process(_request(tmp_path))
    assert excinfo.value.code == "low_extractable_text"


def test_embedding_failure_is_reported(tmp_path, fake_embedder) -> None:
    fake_embedder.fail = True
    with pytest.raises(IngestionError) as excinfo:
        _pipeline(fake_embedder, _client()).process(_request(tmp_path))
    assert excinfo.value.code == "embedding_failed"


def test_wrong_vector_count_is_rejected(tmp_path, fake_embedder) -> None:
    fake_embedder.vector_count_override = 1
    with pytest.raises(IngestionError) as excinfo:
        _pipeline(fake_embedder, _client()).process(_request(tmp_path))
    assert excinfo.value.code == "embedding_failed"


def test_wrong_vector_dimension_is_rejected(tmp_path, fake_embedder) -> None:
    fake_embedder.vector_dim_override = 3
    with pytest.raises(IngestionError) as excinfo:
        _pipeline(fake_embedder, _client()).process(_request(tmp_path))
    assert excinfo.value.code == "embedding_dimension_mismatch"


def test_unavailable_embedder_fails_clearly(tmp_path) -> None:
    pipeline = TrailIngestionPipeline(
        IngestionConfig(min_body_chars=10),
        downloader=PdfDownloader(client=_client(), sleep=lambda _: None),
    )
    with pytest.raises(IngestionError) as excinfo:
        pipeline.process(_request(tmp_path))
    assert excinfo.value.code == "embedding_unavailable"


def test_chunk_metadata_records_embedding_policy(tmp_path, fake_embedder) -> None:
    result = _pipeline(fake_embedder, _client()).process(_request(tmp_path))
    assert all(
        draft.metadata == {"embedding_input_policy": "plain-text"}
        for draft in result.chunks
    )


def test_section_context_policy_is_used_for_embedding_input(
    tmp_path, fake_embedder
) -> None:
    pipeline = _pipeline(
        fake_embedder, _client(), embedding_input_policy="section-context"
    )
    result = pipeline.process(_request(tmp_path))
    embedded = fake_embedder.calls[0]
    assert len(embedded) == len(result.chunks)
    for text, draft in zip(embedded, result.chunks, strict=True):
        assert text.startswith(f"{draft.section_path}\n")


def test_unsupported_normalization_version_is_rejected(tmp_path, fake_embedder) -> None:
    pipeline = TrailIngestionPipeline(
        IngestionConfig(min_body_chars=10, text_normalization_version="v9"),
        embedder=fake_embedder,
        downloader=PdfDownloader(client=_client(), sleep=lambda _: None),
    )
    with pytest.raises(IngestionError) as excinfo:
        pipeline.process(_request(tmp_path))
    assert excinfo.value.code == "unsupported_normalization_version"
