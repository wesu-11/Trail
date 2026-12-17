"""Shared ``all-MiniLM-L6-v2`` embedding provider (CPU-only).

One model, one tokenizer, one normalization policy for both ingested chunks and
user queries.  Ingestion embeds document chunks through ``embed_documents``;
retrieval embeds the question through ``embed_query``.  Using a single class for
both guarantees the query vector lives in exactly the same vector space as the
stored chunk vectors.

Design notes
------------
* The heavy ``SentenceTransformer`` is loaded lazily.  Importing this module,
  constructing the embedder, or pickling it into an ingestion worker never
  imports torch or downloads a model.
* Embedding inputs are never silently truncated.  Every input is tokenized with
  the model's own tokenizer (without truncation) and rejected when it exceeds the
  model's maximum sequence length.
* Vectors are L2-normalized so pgvector's cosine operators rank correctly.  The
  norm is verified after encoding and re-normalized defensively if the model
  rounding drifted.
* The embedder is picklable: the loaded model is dropped from the pickled state
  and lazily reloaded in the child process.  This is required because ingestion
  runs in a ``forkserver``/``spawn`` worker.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from app.interfaces import IngestionError, RetrievalError

logger = logging.getLogger("trail.rag.embeddings")

MINILM_MODEL_NAME = "all-MiniLM-L6-v2"
# Pinned Hugging Face revision of sentence-transformers/all-MiniLM-L6-v2.
# Loading an unpinned revision would silently change the vector space when the
# upstream model is updated, invalidating every stored index.
MINILM_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MINILM_DIMENSION = 384
MINILM_MAX_TOKENS = 256
DEFAULT_REVISION = MINILM_MODEL_REVISION
UNKNOWN_REVISION = "unknown"

# Only an immutable commit revision may be loaded.  Branch names (and tags,
# which can be moved) would silently change the vector space under a fixed
# index version, so anything that is not a full git commit SHA is rejected.
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
MUTABLE_REVISIONS = frozenset(
    {"main", "master", "head", "latest", "dev", "develop", "default", "trunk"}
)

_NORM_TOLERANCE = 1e-3


class MiniLMEmbedder:
    """Sentence Transformers ``all-MiniLM-L6-v2`` embedder with lazy loading."""

    def __init__(
        self,
        *,
        model_name: str = MINILM_MODEL_NAME,
        revision: str = DEFAULT_REVISION,
        dimension: int = MINILM_DIMENSION,
        normalized: bool = True,
        index_version: str = "",
        max_tokens: int = MINILM_MAX_TOKENS,
        device: str = "cpu",
        batch_size: int = 32,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.dimension = dimension
        self.normalized = normalized
        self.index_version = index_version
        self.max_tokens = max_tokens
        self.device = device
        self.batch_size = batch_size
        self._model = model

    @classmethod
    def from_settings(cls, settings: Any) -> MiniLMEmbedder:
        return cls(
            model_name=getattr(settings, "embedding_model", MINILM_MODEL_NAME),
            revision=getattr(settings, "embedding_revision", DEFAULT_REVISION),
            dimension=getattr(settings, "embedding_dim", MINILM_DIMENSION),
            normalized=getattr(settings, "embedding_normalized", True),
            index_version=getattr(settings, "index_version", ""),
            device="cpu",
        )

    # -- lazy model -------------------------------------------------------
    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self) -> Any:
        from sentence_transformers import SentenceTransformer

        problem = revision_problem(self.revision)
        if problem is not None:
            raise IngestionError(
                "The embedding model revision is not immutable; refusing to "
                "load a mutable or unpinned model.",
                code=problem,
                retryable=False,
                details={"model": self.model_name, "revision": self.revision},
            )
        logger.info(
            "Loading embedding model %s@%s on %s",
            self.model_name,
            self.revision,
            self.device,
        )
        model = SentenceTransformer(
            self.model_name,
            revision=self.revision,
            device=self.device,
        )
        return model

    # -- exact token accounting -------------------------------------------
    def count_tokens(self, text: str) -> int:
        """Exact tokenizer count for ``text``, excluding special tokens.

        This is the counter ingestion chunking must use: the approximate
        counter underestimates WordPiece counts for math, citations and
        hyphenated compounds, which produced chunks longer than the model's
        256-token limit.  Special tokens are accounted for separately by the
        pipeline (``IngestionConfig.special_tokens``).
        """

        return len(self._token_ids(text, add_special_tokens=False))

    def count_input_tokens(self, text: str) -> int:
        """Exact count of what the model actually receives: text plus specials.

        ``[CLS]``/``[SEP]`` are added by the tokenizer, so this is the only
        count that can authoritatively enforce the 256-token sequence limit.
        """

        return len(self._token_ids(text, add_special_tokens=True))

    def _token_ids(self, text: str, *, add_special_tokens: bool) -> list[int]:
        return self.model.tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            truncation=False,
        )["input_ids"]

    # -- embedding --------------------------------------------------------
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._check_lengths(texts, IngestionError, "chunk")
        vectors = self._encode(texts)
        return self._validate_vectors(vectors, len(texts), IngestionError)

    def embed_query(self, text: str) -> list[float]:
        self._check_lengths([text], RetrievalError, "query")
        vectors = self._encode([text])
        return self._validate_vectors(vectors, 1, RetrievalError)[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        try:
            encoded = self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalized,
                convert_to_numpy=True,
                show_progress_bar=False,
                device=self.device,
            )
        except Exception as exc:  # noqa: BLE001 - model/runtime errors are opaque
            raise IngestionError(
                "Embedding failed.",
                code="embedding_failed",
                retryable=False,
                details={"cause": type(exc).__name__},
            ) from exc
        return [[float(value) for value in vector] for vector in encoded]

    def _check_lengths(
        self,
        texts: list[str],
        error_type: type[IngestionError] | type[RetrievalError],
        label: str,
    ) -> None:
        for index, text in enumerate(texts):
            token_count = self.count_input_tokens(text)
            if token_count > self.max_tokens:
                raise error_type(
                    "An embedding input exceeds the model's maximum length; "
                    "inputs are never truncated.",
                    code="embedding_input_too_long",
                    retryable=False,
                    details={
                        "input": label,
                        "index": index,
                        "tokens": token_count,
                        "max_tokens": self.max_tokens,
                    },
                )

    def _validate_vectors(
        self,
        vectors: list[list[float]],
        expected: int,
        error_type: type[IngestionError] | type[RetrievalError],
    ) -> list[list[float]]:
        if len(vectors) != expected:
            raise error_type(
                "The embedding provider returned the wrong number of vectors.",
                code="embedding_failed",
                retryable=False,
                details={"expected": expected, "actual": len(vectors)},
            )
        validated: list[list[float]] = []
        for vector in vectors:
            if len(vector) != self.dimension:
                raise error_type(
                    "An embedding has the wrong dimension.",
                    code="embedding_dimension_mismatch",
                    retryable=False,
                    details={
                        "expected": self.dimension,
                        "actual": len(vector),
                    },
                )
            if self.normalized:
                vector = _ensure_normalized(vector)
            validated.append(vector)
        return validated

    # -- pickling ---------------------------------------------------------
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_model"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)


def _ensure_normalized(vector: list[float]) -> list[float]:
    squared = sum(value * value for value in vector)
    norm = squared**0.5
    if norm == 0.0:
        raise IngestionError(
            "The embedding provider returned a zero vector.",
            code="embedding_failed",
            retryable=False,
        )
    if abs(norm - 1.0) <= _NORM_TOLERANCE:
        return vector
    logger.debug("Re-normalizing embedding with norm %.6f", norm)
    return [value / norm for value in vector]


def revision_problem(revision: str) -> str | None:
    """Return an error code when ``revision`` is not an immutable commit SHA."""

    value = (revision or "").strip().lower()
    if not value or value == UNKNOWN_REVISION:
        return "embedding_revision_unset"
    if value in MUTABLE_REVISIONS:
        return "embedding_revision_mutable"
    if not _COMMIT_SHA_RE.match(value):
        return "embedding_revision_not_immutable"
    return None


__all__ = [
    "DEFAULT_REVISION",
    "MINILM_DIMENSION",
    "MINILM_MAX_TOKENS",
    "MINILM_MODEL_NAME",
    "MINILM_MODEL_REVISION",
    "MUTABLE_REVISIONS",
    "UNKNOWN_REVISION",
    "MiniLMEmbedder",
    "revision_problem",
]
