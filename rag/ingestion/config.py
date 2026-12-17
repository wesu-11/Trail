"""Configuration for the ingestion pipeline.

``IngestionConfig`` is intentionally independent from the backend ``Settings``
class.  ``from_settings`` reads the shared values by attribute name so the backend
can pass its own settings object without the ``rag`` package importing ``app``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MINILM_MAX_SEQUENCE_LENGTH = 256
MINILM_SPECIAL_TOKENS = 2  # [CLS] and [SEP]

# Chunk text budget after reserving the model's special tokens.  The embedding
# context (title/section path) is subtracted again by the chunker when needed.
DEFAULT_CHUNK_MAX_TOKENS = MINILM_MAX_SEQUENCE_LENGTH - MINILM_SPECIAL_TOKENS
DEFAULT_CHUNK_OVERLAP_TOKENS = 25
# v2: section-run chunking, table-aware splitting/flags, front-matter and
# inline-abstract materialisation, and heading/dehyphenation fixes.
# v4: exact tokenizer by default when the embedder provides one, Unicode
# sentence boundaries, verified character bisection for oversized words, and
# whitespace-preserving spans (sentence/word/line segments partition each
# section run instead of dropping separators at chunk boundaries). An
# earlier unmerged development version of this work was labelled v3 but was
# never released from main (v2); v4 additionally guarantees that any index
# created from that intermediate code cannot be mixed with this one.
# Changing this invalidates stored indexes: existing papers must be
# re-ingested (force reprocessing) before they are searchable again.
DEFAULT_CHUNKING_VERSION = "v4"
DEFAULT_TEXT_NORMALIZATION_VERSION = "v1"
DEFAULT_EMBEDDING_INPUT_POLICY = "plain-text"
DEFAULT_MIN_BODY_CHARS = 200


@dataclass(frozen=True, slots=True)
class IngestionConfig:
    chunk_max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    chunking_version: str = DEFAULT_CHUNKING_VERSION
    text_normalization_version: str = DEFAULT_TEXT_NORMALIZATION_VERSION
    embedding_input_policy: str = DEFAULT_EMBEDDING_INPUT_POLICY
    min_body_chars: int = DEFAULT_MIN_BODY_CHARS
    download_timeout_seconds: float = 30.0
    download_max_bytes: int = 100 * 1024 * 1024
    download_max_retries: int = 2
    embedding_batch_size: int = 32
    special_tokens: int = MINILM_SPECIAL_TOKENS
    arxiv_timeout_seconds: float = 15.0
    arxiv_max_retries: int = 2
    max_pages: int | None = None
    keep_acknowledgements: bool = False

    def __post_init__(self) -> None:
        if self.chunk_max_tokens <= 0:
            raise ValueError("chunk_max_tokens must be positive")
        if self.chunk_overlap_tokens < 0:
            raise ValueError("chunk_overlap_tokens must not be negative")
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than the maximum")
        if self.download_max_bytes <= 0:
            raise ValueError("download_max_bytes must be positive")
        if self.embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be positive")
        if self.special_tokens < 0:
            raise ValueError("special_tokens must not be negative")

    @classmethod
    def from_settings(cls, settings: Any) -> IngestionConfig:
        """Build a config from the backend settings object using attribute names."""

        def read(name: str, default: Any) -> Any:
            return getattr(settings, name, default)

        return cls(
            chunk_max_tokens=read("chunk_max_tokens", DEFAULT_CHUNK_MAX_TOKENS),
            chunk_overlap_tokens=read(
                "chunk_overlap_tokens", DEFAULT_CHUNK_OVERLAP_TOKENS
            ),
            chunking_version=read("chunking_version", DEFAULT_CHUNKING_VERSION),
            text_normalization_version=read(
                "text_normalization_version", DEFAULT_TEXT_NORMALIZATION_VERSION
            ),
            embedding_input_policy=read(
                "embedding_input_policy", DEFAULT_EMBEDDING_INPUT_POLICY
            ),
            download_timeout_seconds=read("ingestion_download_timeout_seconds", 30.0),
            download_max_bytes=read("ingestion_download_max_bytes", 100 * 1024 * 1024),
            download_max_retries=read("ingestion_download_max_retries", 2),
            embedding_batch_size=read("ingestion_embedding_batch_size", 32),
            max_pages=read("ingestion_max_pages", None),
            keep_acknowledgements=read("ingestion_keep_acknowledgements", False),
            arxiv_timeout_seconds=read("arxiv_timeout_seconds", 15.0),
            arxiv_max_retries=read("arxiv_max_retries", 2),
        )


__all__ = [
    "DEFAULT_CHUNK_MAX_TOKENS",
    "DEFAULT_CHUNK_OVERLAP_TOKENS",
    "DEFAULT_CHUNKING_VERSION",
    "DEFAULT_EMBEDDING_INPUT_POLICY",
    "DEFAULT_MIN_BODY_CHARS",
    "DEFAULT_TEXT_NORMALIZATION_VERSION",
    "IngestionConfig",
    "MINILM_MAX_SEQUENCE_LENGTH",
    "MINILM_SPECIAL_TOKENS",
]
