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
* Loaded models are cached process-locally and shared between embedder
  instances with the same configuration, behind a lock so concurrent first
  use loads exactly once.  The cache never crosses process boundaries: a
  worker child (fresh interpreter) loads its own copy, so on a 1 GB host the
  peak while a loaded parent search-serves is parent + one worker copy.
* Model weights are cached on disk under ``cache_dir`` (derived from the
  persistent data directory by ``from_settings``) so deploys do not
  re-download them; this is separate from the in-memory reuse above.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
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


ModelFactory = Callable[..., Any]

# Cap torch compute threads at this many even on large hosts: MiniLM is tiny
# and extra threads measured slower (oversubscription) past 4 locally.
_MAX_TORCH_THREADS = 4


class MiniLMEmbedder:
    """Sentence Transformers ``all-MiniLM-L6-v2`` embedder with lazy loading.

    One loaded model is shared process-wide between instances with the same
    ``(model_name, revision, device)`` key; the first concurrent caller loads
    it under a lock while the others wait and reuse the result.

    Synchronization is split in two: ``_init_lock`` serializes loading only
    (held across the slow load/download), while ``_lifecycle_lock`` guards
    brief state reads/writes (closed flag, model references, shared cache).
    ``close()`` takes only the lifecycle lock, so shutdown never waits for
    an in-progress load; the loader re-checks the closed flag before
    publishing and discards its result instead.  Lock order is always
    init -> lifecycle; ``close`` never takes the init lock.
    """

    _shared_models: dict[tuple[str, str, str], Any] = {}
    _load_counts: dict[tuple[str, str, str], int] = {}
    _init_lock = threading.Lock()
    _lifecycle_lock = threading.Lock()
    # Backwards-compatible alias for the shared-state lock.
    _shared_lock = _lifecycle_lock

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
        cache_dir: str | None = None,
        torch_threads: int = 0,
        inference_concurrency: int = 2,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.dimension = dimension
        self.normalized = normalized
        self.index_version = index_version
        self.max_tokens = max_tokens
        self.device = device
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.torch_threads = torch_threads
        self.inference_concurrency = max(1, int(inference_concurrency))
        self.model_factory = model_factory
        self._model = model
        self._load_error: str | None = None
        self._closed = False
        self._inference_semaphore = threading.BoundedSemaphore(
            self.inference_concurrency
        )

    @classmethod
    def from_settings(
        cls, settings: Any, *, model_factory: ModelFactory | None = None
    ) -> MiniLMEmbedder:
        return cls(
            model_name=getattr(settings, "embedding_model", MINILM_MODEL_NAME),
            revision=getattr(settings, "embedding_revision", DEFAULT_REVISION),
            dimension=getattr(settings, "embedding_dim", MINILM_DIMENSION),
            normalized=getattr(settings, "embedding_normalized", True),
            index_version=getattr(settings, "index_version", ""),
            device="cpu",
            cache_dir=cls._cache_dir_from_settings(settings),
            torch_threads=getattr(settings, "embedding_torch_threads", 0) or 0,
            inference_concurrency=getattr(
                settings, "embedding_inference_concurrency", 2
            )
            or 2,
            model_factory=model_factory,
        )

    @staticmethod
    def _cache_dir_from_settings(settings: Any) -> str | None:
        """Disk cache for model weights, on the persistent data volume.

        An explicit ``embedding_cache_dir`` wins.  A pre-existing ``HF_HOME``
        or ``SENTENCE_TRANSFORMERS_HOME`` environment configuration is
        respected (the library default applies).  Otherwise weights live
        under ``<data_dir>/huggingface`` so they survive deploys when
        ``data_dir`` is the Railway persistent volume.
        """

        explicit = getattr(settings, "embedding_cache_dir", None)
        if explicit:
            return str(explicit)
        if os.environ.get("HF_HOME") or os.environ.get("SENTENCE_TRANSFORMERS_HOME"):
            return None
        data_dir = getattr(settings, "data_dir", None)
        if data_dir:
            return str(Path(data_dir) / "huggingface")
        return None

    def _cache_key(self) -> tuple[str, str, str]:
        return (self.model_name, self.revision, self.device)

    def _raise_if_closed(self) -> None:
        raise IngestionError(
            "The embedding model is closed.",
            code="embedding_closed",
            retryable=False,
            details={"model": self.model_name, "revision": self.revision},
        )

    # -- lazy model -------------------------------------------------------
    @property
    def model(self) -> Any:
        # Snapshot under the lifecycle lock: the closed check and the model
        # reference are read atomically, so a concurrent close() can never
        # make this return None, and a returned reference stays valid for
        # the caller's inference even if close() runs right afterwards.
        with type(self)._lifecycle_lock:
            if self._closed:
                self._raise_if_closed()
            if self._model is not None:
                return self._model
            shared = type(self)._shared_models.get(self._cache_key())
            if shared is not None:
                self._model = shared
                return shared

        # Slow path: serialize loaders on the init lock only.  The lifecycle
        # lock is released during the load, so close() never waits on it.
        with type(self)._init_lock:
            with type(self)._lifecycle_lock:
                if self._closed:
                    self._raise_if_closed()
                if self._model is not None:
                    return self._model
                shared = type(self)._shared_models.get(self._cache_key())
                if shared is not None:
                    self._model = shared
                    return shared
            try:
                loaded = self._load_model()
            except IngestionError as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise IngestionError(
                    "The embedding model failed to load.",
                    code="embedding_failed",
                    retryable=True,
                    details={
                        "model": self.model_name,
                        "revision": self.revision,
                        "cause": type(exc).__name__,
                    },
                ) from exc
            with type(self)._lifecycle_lock:
                # Shutdown may have begun during the load: discard the
                # result instead of publishing it into a closed service.
                if self._closed:
                    self._raise_if_closed()
                existing = type(self)._shared_models.get(self._cache_key())
                if existing is not None:
                    self._model = existing
                    return existing
                type(self)._shared_models[self._cache_key()] = loaded
                key = self._cache_key()
                type(self)._load_counts[key] = type(self)._load_counts.get(key, 0) + 1
                self._load_error = None
                self._model = loaded
                return loaded

    def _load_model(self) -> Any:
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
            "Loading embedding model %s@%s on %s (resolved_cache_dir=%r)",
            self.model_name,
            self.revision,
            self.device,
            self.cache_dir,
        )
        self._ensure_cache_dir_usable()
        started = time.perf_counter()
        if self.model_factory is not None:
            model = self.model_factory(
                self.model_name,
                revision=self.revision,
                device=self.device,
                cache_folder=self.cache_dir,
            )
        else:
            self._apply_inference_settings()
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self.model_name,
                revision=self.revision,
                device=self.device,
                cache_folder=self.cache_dir,
            )
        logger.info(
            "Loaded embedding model %s@%s in %.2fs",
            self.model_name,
            self.revision,
            time.perf_counter() - started,
        )
        return model

    def _ensure_cache_dir_usable(self) -> None:
        """Fail fast unless the weights cache directory exists and is writable.

        Presence is not enough (a read-only mount would pass ``mkdir`` with
        ``exist_ok`` and then fail deep inside the download), so a uniquely
        named probe file is created, written and removed in the directory.
        """

        if not self.cache_dir:
            return
        cache_path = Path(self.cache_dir)
        try:
            cache_path.mkdir(parents=True, exist_ok=True)
            fd, probe_name = tempfile.mkstemp(
                prefix=".embedding-cache-probe-", dir=cache_path
            )
            try:
                os.write(fd, b"ok")
            finally:
                os.close(fd)
                Path(probe_name).unlink(missing_ok=True)
        except OSError as exc:
            raise IngestionError(
                "The embedding model cache directory is not usable.",
                code="embedding_failed",
                retryable=True,
                details={
                    "cache_dir": self.cache_dir,
                    "cause": type(exc).__name__,
                    "hint": (
                        "Mount the Railway persistent volume at DATA_DIR "
                        "(absolute path) or set EMBEDDING_CACHE_DIR to a "
                        "writable directory on that volume."
                    ),
                },
            ) from exc

    def _resolve_torch_threads(self) -> int:
        if self.torch_threads and self.torch_threads > 0:
            return int(self.torch_threads)
        try:
            available = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            available = os.cpu_count() or 1
        return max(1, min(_MAX_TORCH_THREADS, available))

    def _apply_inference_settings(self) -> None:
        """Cap torch threads (tokenizers parallelism off) before loading."""

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch

        desired = self._resolve_torch_threads()
        if torch.get_num_threads() != desired:
            torch.set_num_threads(desired)
        logger.debug(
            "Embedding torch threads=%s (affinity=%s)",
            desired,
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else "?",
        )

    # -- lifecycle --------------------------------------------------------
    def _is_loaded_locked(self) -> bool:
        return self._model is not None or self._cache_key() in type(self)._shared_models

    @property
    def is_loaded(self) -> bool:
        with type(self)._lifecycle_lock:
            return self._is_loaded_locked()

    def load_state(self) -> dict[str, Any]:
        """Observable lifecycle state (never triggers a load)."""

        key = self._cache_key()
        with type(self)._lifecycle_lock:
            loaded = self._is_loaded_locked()
            closed = self._closed
            load_count = type(self)._load_counts.get(key, 0)
            last_error = self._load_error
        return {
            "loaded": loaded,
            "closed": closed,
            "model_name": self.model_name,
            "revision": self.revision,
            "device": self.device,
            "cache_dir": self.cache_dir,
            "torch_threads": self._resolve_torch_threads(),
            "load_count": load_count,
            "last_error": last_error,
        }

    def warm_up(self, text: str = "Embedding model warm-up.") -> float:
        """Load the model and run one tiny embedding; return elapsed seconds."""

        started = time.perf_counter()
        self.embed_documents([text])
        elapsed = time.perf_counter() - started
        logger.info("Embedding model warm-up completed in %.2fs", elapsed)
        return elapsed

    def close(self) -> None:
        """Mark closed and release this process's cached model entry.

        Terminal for this instance and non-blocking: it takes only the
        lifecycle lock, never the init lock, so it returns immediately even
        while a load/download is in progress.  Afterwards no initialization
        can occur through this instance (loaders re-check ``_closed``
        before publishing and discard their result; threads waiting for
        the init lock fail with ``embedding_closed``), and an inference
        already holding a model reference keeps it valid.  Idempotent.  A
        fresh instance with the same configuration may load again.
        """

        with type(self)._lifecycle_lock:
            self._closed = True
            if (
                self._model is not None
                and type(self)._shared_models.get(self._cache_key()) is self._model
            ):
                del type(self)._shared_models[self._cache_key()]
            self._model = None

    @classmethod
    def _reset_shared_cache(cls) -> None:
        """Test hook: forget every cached model and load counter."""

        with cls._shared_lock:
            cls._shared_models.clear()
            cls._load_counts.clear()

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
        # Bound concurrent encodes: each batch allocates activations, and
        # unbounded concurrent Search/Ask encodes oversubscribe CPU threads
        # on the small production host.  Tokenizer checks stay outside.
        with self._inference_semaphore:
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
        if hasattr(encoded, "tolist"):
            return encoded.tolist()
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
        # Locks/semaphores are process-local and not picklable; the loaded
        # model is dropped too, and the child reloads its own copy behind
        # its own lock/semaphore on first use.
        state.pop("_inference_semaphore", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._model = None
        self._closed = bool(state.get("_closed", False))
        self._load_error = state.get("_load_error")
        self._inference_semaphore = threading.BoundedSemaphore(
            max(1, int(state.get("inference_concurrency", 2)))
        )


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
