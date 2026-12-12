"""Configuration for the ingestion pipeline.

``IngestionConfig`` is intentionally independent from the backend ``Settings``
class.  ``from_settings`` reads the shared values by attribute name so the backend
can pass its own settings object without the ``rag`` package importing ``app``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_CHUNK_MAX_TOKENS = 512
DEFAULT_CHUNK_OVERLAP_TOKENS = 51
DEFAULT_CHUNKING_VERSION = "v1"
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
]
