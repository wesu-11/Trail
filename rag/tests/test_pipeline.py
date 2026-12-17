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
    assert result.chunking_version == IngestionConfig().chunking_version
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


def test_chunk_metadata_records_ids_and_embedding_policy(
    tmp_path, fake_embedder
) -> None:
    request = _request(tmp_path)
    result = _pipeline(fake_embedder, _client()).process(request)
    for draft in result.chunks:
        assert draft.metadata == {
            "embedding_input_policy": "plain-text",
            "paper_id": str(request.paper_id),
            "document_id": str(request.document_id),
            "external_id": request.external_id,
        }


def test_section_context_policy_is_used_for_embedding_input(
    tmp_path, fake_embedder
) -> None:
    request = _request(tmp_path)
    pipeline = _pipeline(
        fake_embedder, _client(), embedding_input_policy="section-context"
    )
    result = pipeline.process(request)
    embedded = fake_embedder.calls[0]
    assert len(embedded) == len(result.chunks)
    for text, draft in zip(embedded, result.chunks, strict=True):
        assert text.startswith(f"{request.title}\n{draft.section_path}\n")


def test_unsupported_normalization_version_is_rejected(tmp_path, fake_embedder) -> None:
    pipeline = TrailIngestionPipeline(
        IngestionConfig(min_body_chars=10, text_normalization_version="v9"),
        embedder=fake_embedder,
        downloader=PdfDownloader(client=_client(), sleep=lambda _: None),
    )
    with pytest.raises(IngestionError) as excinfo:
        pipeline.process(_request(tmp_path))
    assert excinfo.value.code == "unsupported_normalization_version"


class _CancelAfterFirstBatchEmbedder:
    model_name = "all-MiniLM-L6-v2"
    revision = "test-revision"
    dimension = 384
    normalized = True
    index_version = "test-index"
    max_tokens = 256

    def __init__(self, cancel: threading.Event) -> None:
        self.cancel = cancel
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.cancel.set()
        return [[0.1] * self.dimension for _ in texts]


def test_cancellation_is_checked_between_embedding_batches(
    tmp_path, fake_embedder
) -> None:
    cancel = threading.Event()
    embedder = _CancelAfterFirstBatchEmbedder(cancel)
    pipeline = TrailIngestionPipeline(
        IngestionConfig(min_body_chars=10, embedding_batch_size=1),
        embedder=embedder,
        downloader=PdfDownloader(client=_client(), sleep=lambda _: None),
    )
    with pytest.raises(IngestionError) as excinfo:
        pipeline.process(_request(tmp_path, cancel_event=cancel))
    assert excinfo.value.code == "ingestion_cancelled"
    assert embedder.calls == 1


def test_embedding_batch_size_is_honored(tmp_path, fake_embedder) -> None:
    pipeline = TrailIngestionPipeline(
        IngestionConfig(min_body_chars=10, embedding_batch_size=2),
        embedder=fake_embedder,
        downloader=PdfDownloader(client=_client(), sleep=lambda _: None),
    )
    result = pipeline.process(_request(tmp_path))
    assert len(fake_embedder.calls) == (len(result.chunks) + 1) // 2
    assert all(len(batch) <= 2 for batch in fake_embedder.calls)
    assert sum(len(batch) for batch in fake_embedder.calls) == len(result.chunks)


def test_chunk_size_above_embedding_limit_is_rejected(tmp_path, fake_embedder) -> None:
    with pytest.raises(IngestionError) as excinfo:
        _pipeline(
            fake_embedder,
            _client(),
            chunk_max_tokens=300,
            chunk_overlap_tokens=10,
        ).process(_request(tmp_path))
    assert excinfo.value.code == "chunk_size_exceeds_embedding_limit"


def test_special_tokens_are_reserved(tmp_path, fake_embedder) -> None:
    with pytest.raises(IngestionError) as excinfo:
        _pipeline(
            fake_embedder,
            _client(),
            chunk_max_tokens=254,
            chunk_overlap_tokens=10,
            special_tokens=3,
        ).process(_request(tmp_path))
    assert excinfo.value.code == "chunk_size_exceeds_embedding_limit"


class _FixedChunker:
    def __init__(self, text: str) -> None:
        self.text = text

    def chunk(self, document, *, title=None):
        from rag.ingestion.types import ChunkSpan

        return [
            ChunkSpan(
                text=self.text,
                char_start=0,
                char_end=len(self.text),
                page_start=1,
                page_end=1,
                section_path="1 Intro",
                section_level=1,
                token_count=len(self.text),
            )
        ]


class _SpecialAwareEmbedder:
    model_name = "all-MiniLM-L6-v2"
    revision = "test-revision"
    dimension = 384
    normalized = True
    index_version = "test-index"
    max_tokens = 10

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def count_tokens(self, text: str) -> int:
        return len(text)

    def count_input_tokens(self, text: str) -> int:
        # The real tokenizer adds more than the configured constant here.
        return len(text) + 5

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.0] * self.dimension for _ in texts]


def test_final_validation_uses_the_exact_input_token_count(tmp_path) -> None:
    embedder = _SpecialAwareEmbedder()
    pipeline = TrailIngestionPipeline(
        IngestionConfig(
            min_body_chars=10,
            chunk_max_tokens=8,
            chunk_overlap_tokens=0,
            special_tokens=2,
        ),
        embedder=embedder,
        downloader=PdfDownloader(client=_client(), sleep=lambda _: None),
        chunker=_FixedChunker("abcdefg"),
    )

    with pytest.raises(IngestionError) as excinfo:
        pipeline.process(_request(tmp_path))

    assert excinfo.value.code == "embedding_input_too_long"
    assert excinfo.value.details["chunk_index"] == 0
    # The old counter+constant check (7 + 2 <= 10) would have embedded this.
    assert embedder.calls == []


def test_pipeline_uses_the_embedder_tokenizer_by_default() -> None:
    embedder = _SpecialAwareEmbedder()
    pipeline = TrailIngestionPipeline(IngestionConfig(), embedder=embedder)

    # The heuristic would count "abcd" as one word token.
    assert pipeline.token_counter("abcd") == 4
    assert pipeline.chunker.token_counter("abcd") == 4


class _OversizedChunker:
    def chunk(self, document, *, title=None):
        from rag.ingestion.types import ChunkSpan

        text = "word " * 300
        return [
            ChunkSpan(
                text=text,
                char_start=0,
                char_end=len(text),
                page_start=1,
                page_end=1,
                section_path="1 Intro",
                section_level=1,
                token_count=300,
            )
        ]


def test_embedding_inputs_are_never_silently_truncated(tmp_path, fake_embedder) -> None:
    pipeline = TrailIngestionPipeline(
        IngestionConfig(min_body_chars=10),
        embedder=fake_embedder,
        downloader=PdfDownloader(client=_client(), sleep=lambda _: None),
        chunker=_OversizedChunker(),
    )
    with pytest.raises(IngestionError) as excinfo:
        pipeline.process(_request(tmp_path))
    assert excinfo.value.code == "embedding_input_too_long"
    assert fake_embedder.calls == []


def test_section_context_stays_within_model_limit(tmp_path, fake_embedder) -> None:
    from rag.ingestion.tokens import estimate_tokens

    pipeline = _pipeline(
        fake_embedder, _client(), embedding_input_policy="section-context"
    )
    pipeline.process(_request(tmp_path))
    inputs = [text for batch in fake_embedder.calls for text in batch]
    assert inputs
    assert max(estimate_tokens(text) for text in inputs) + 2 <= 256


def test_empty_title_is_resolved_from_arxiv_metadata(tmp_path, fake_embedder) -> None:
    pipeline = _pipeline(
        fake_embedder, _client(), embedding_input_policy="section-context"
    )
    pipeline.process(_request(tmp_path, title=""))
    first_input = fake_embedder.calls[0][0]
    assert first_input.startswith("Example Paper Title\n")


def test_empty_title_falls_back_to_external_id(tmp_path, fake_embedder) -> None:
    pipeline = TrailIngestionPipeline(
        IngestionConfig(min_body_chars=10, embedding_input_policy="section-context"),
        embedder=fake_embedder,
        downloader=PdfDownloader(client=_client(), sleep=lambda _: None),
    )
    pipeline.process(_request(tmp_path, title=""))
    assert fake_embedder.calls[0][0].startswith("2401.00001\n")


def test_max_pages_setting_is_honored(tmp_path, fake_embedder) -> None:
    result = _pipeline(fake_embedder, _client(), max_pages=1).process(
        _request(tmp_path)
    )
    assert result.page_count == 1
    assert "max_pages_reached" in result.warnings


def test_references_only_pdf_is_not_ready(tmp_path, fake_embedder) -> None:
    references_page = [
        (72, 740, "References", 14),
        (
            72,
            720,
            "[1] A. Author. A sufficiently long reference entry about PDF ingestion. "
            "Journal of Examples, 2020.",
        ),
        (
            72,
            700,
            "[2] B. Writer. Another sufficiently long reference entry about chunking. "
            "Conference of Examples, 2021.",
        ),
    ]
    pdf = build_pdf([references_page])
    with pytest.raises(IngestionError) as excinfo:
        _pipeline(fake_embedder, _client(pdf=pdf)).process(_request(tmp_path))
    assert excinfo.value.code == "no_chunkable_text"


class _PartialExtractor:
    def extract(self, path, *, max_pages=None):
        from rag.ingestion.types import Line, PageText, RawExtraction

        return RawExtraction(
            pages=[
                PageText(
                    number=1,
                    width=612,
                    height=792,
                    lines=[
                        Line(text="Some extracted text that is long enough.", page=1)
                    ],
                )
            ],
            parser_name="stub",
            parser_version="1",
            warnings=["page_2_extraction_failed"],
        )


def test_partial_extraction_is_not_marked_ready(tmp_path, fake_embedder) -> None:
    pipeline = TrailIngestionPipeline(
        IngestionConfig(min_body_chars=10),
        embedder=fake_embedder,
        downloader=PdfDownloader(client=_client(), sleep=lambda _: None),
        extractor=_PartialExtractor(),
    )
    with pytest.raises(IngestionError) as excinfo:
        pipeline.process(_request(tmp_path))
    assert excinfo.value.code == "partial_extraction"


def test_build_pipeline_uses_the_embedder_tokenizer(fake_embedder) -> None:
    from rag.ingestion.factory import build_pipeline

    class ExactEmbedder:
        model_name = "all-MiniLM-L6-v2"
        revision = "test-revision"
        dimension = 384
        normalized = True
        index_version = "test-index"
        max_tokens = 256

        def count_tokens(self, text: str) -> int:
            return len(text) * 2

        def embed_documents(self, texts):
            return [[0.0] * 384 for _ in texts]

    pipeline = build_pipeline(object(), embedder=ExactEmbedder())
    # Chunking must use the exact counter, not the approximate default.
    assert pipeline.token_counter("abcd") == 8
    assert pipeline.chunker.token_counter("abcd") == 8
