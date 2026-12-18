"""Embedding model lifecycle tests with controlled factories (no downloads).

These pin the process-local sharing contract: one loaded model per
configuration per process, exactly one load under concurrent first use,
observable failures with retry, warm-up, cache-dir resolution, thread caps,
and pickle/process-local semantics for multiprocessing workers.
"""

from __future__ import annotations

import multiprocessing
import pickle
import threading
import time
from types import SimpleNamespace

import pytest
from app.interfaces import IngestionError

from rag.embeddings import MiniLMEmbedder

REV_A = "a" * 40
REV_B = "b" * 40


@pytest.fixture(autouse=True)
def _reset_shared_cache():
    MiniLMEmbedder._reset_shared_cache()
    yield
    MiniLMEmbedder._reset_shared_cache()


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False, truncation=False):
        ids = [1000 + index for index in range(len(text.split()))]
        if add_special_tokens:
            ids = [101] + ids + [102]
        return {"input_ids": ids}


class FakeModel:
    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()
        self.encode_log: list[list[str]] = []
        self.encode_started: threading.Event | None = None
        self.encode_release: threading.Event | None = None

    def encode(self, texts, **kwargs):
        import numpy as np

        if self.encode_release is not None:
            assert self.encode_started is not None
            self.encode_started.set()
            assert self.encode_release.wait(timeout=10)
        self.encode_log.append(list(texts))
        # Ones vector: norm 20, so the embedder's renormalisation is exercised.
        return np.ones((len(texts), 384), dtype="float32")


class CountingFactory:
    """Picklable model factory double recording every construction."""

    def __init__(self, *, delay: float = 0.0, fail_first: bool = False) -> None:
        self.delay = delay
        self.fail_first = fail_first
        self.calls: list[dict] = []
        self.model = FakeModel()

    def __call__(self, model_name, *, revision, device, cache_folder):
        self.calls.append(
            {
                "model_name": model_name,
                "revision": revision,
                "device": device,
                "cache_folder": cache_folder,
            }
        )
        if self.delay:
            time.sleep(self.delay)
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("factory boom")
        return self.model


def _embedder(factory=None, **overrides) -> MiniLMEmbedder:
    kwargs = {
        "revision": REV_A,
        "index_version": "test-index",
        "model_factory": factory or CountingFactory(),
    }
    kwargs.update(overrides)
    return MiniLMEmbedder(**kwargs)


def test_model_loads_once_across_repeated_use():
    factory = CountingFactory()
    embedder = _embedder(factory)

    assert embedder.model is embedder.model
    assert len(embedder.embed_query("what dropout?")) == 384
    assert len(embedder.embed_documents(["one", "two"])) == 2
    assert embedder.count_tokens("one two three") == 3

    assert len(factory.calls) == 1
    state = embedder.load_state()
    assert state["loaded"] is True
    assert state["load_count"] == 1
    assert state["last_error"] is None


def test_separate_instances_share_one_loaded_model():
    first_factory = CountingFactory()
    second_factory = CountingFactory()
    first = _embedder(first_factory)
    second = _embedder(second_factory)

    loaded = first.model
    assert second.model is loaded
    assert len(first_factory.calls) == 1
    assert second_factory.calls == []


def test_different_revision_loads_separately():
    first = _embedder(revision=REV_A)
    second = _embedder(revision=REV_B)

    assert second.model is not first.model
    assert len(first.model_factory.calls) == 1
    assert len(second.model_factory.calls) == 1


def test_concurrent_first_use_loads_exactly_once():
    factory = CountingFactory(delay=0.25)
    embedder = _embedder(factory)
    barrier = threading.Barrier(8)
    results: list[list[float]] = []
    errors: list[BaseException] = []

    def first_use(index: int) -> None:
        try:
            barrier.wait(timeout=10)
            if index % 2:
                results.append(embedder.embed_query("what dropout?"))
            else:
                results.append(embedder.model.encode(["x"])[0].tolist())
        except BaseException as exc:  # noqa: BLE001 - collected and asserted below
            errors.append(exc)

    threads = [threading.Thread(target=first_use, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert errors == []
    assert len(results) == 8
    assert all(len(vector) == 384 for vector in results)
    assert len(factory.calls) == 1
    assert embedder.load_state()["load_count"] == 1


def test_concurrent_inference_all_succeed_and_stay_normalized():
    embedder = _embedder()
    _ = embedder.model
    errors: list[BaseException] = []

    def query(index: int) -> None:
        try:
            vector = embedder.embed_query(f"question {index}")
            assert len(vector) == 384
            norm = sum(value * value for value in vector) ** 0.5
            assert abs(norm - 1.0) < 1e-6
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=query, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert errors == []
    assert embedder.load_state()["load_count"] == 1


def test_warm_up_loads_encodes_and_reuses():
    factory = CountingFactory()
    embedder = _embedder(factory)

    elapsed = embedder.warm_up()
    assert elapsed >= 0
    assert len(factory.calls) == 1
    assert factory.model.encode_log == [["Embedding model warm-up."]]
    assert embedder.is_loaded

    embedder.warm_up()
    assert len(factory.calls) == 1  # no reload
    assert len(factory.model.encode_log) == 2


def test_load_failure_is_observable_and_retryable():
    factory = CountingFactory(fail_first=True)
    embedder = _embedder(factory)

    with pytest.raises(IngestionError) as excinfo:
        embedder.embed_query("what dropout?")
    assert excinfo.value.code == "embedding_failed"
    assert excinfo.value.details["cause"] == "RuntimeError"

    state = embedder.load_state()
    assert state["loaded"] is False
    assert "factory boom" in state["last_error"]
    assert state["load_count"] == 0

    assert len(embedder.embed_query("what dropout?")) == 384
    assert len(factory.calls) == 2
    assert embedder.load_state()["load_count"] == 1
    assert embedder.load_state()["last_error"] is None


def test_unpinned_revision_rejected_before_factory_is_called():
    factory = CountingFactory()
    embedder = _embedder(factory, revision="main")

    with pytest.raises(IngestionError) as excinfo:
        _ = embedder.model
    assert excinfo.value.code == "embedding_revision_mutable"
    assert factory.calls == []


def test_explicit_cache_dir_reaches_the_factory():
    factory = CountingFactory()
    embedder = _embedder(factory, cache_dir="/tmp/model-cache")
    _ = embedder.model
    assert factory.calls[0]["cache_folder"] == "/tmp/model-cache"
    assert embedder.load_state()["cache_dir"] == "/tmp/model-cache"


def _settings(**overrides):
    values = {
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_revision": REV_A,
        "embedding_dim": 384,
        "embedding_normalized": True,
        "index_version": "idx",
        "data_dir": "/data",
        "embedding_cache_dir": None,
        "embedding_torch_threads": 0,
        "embedding_inference_concurrency": 3,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_cache_dir_derived_from_data_dir_by_default(monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising=False)
    embedder = MiniLMEmbedder.from_settings(
        _settings(), model_factory=CountingFactory()
    )
    assert embedder.cache_dir == "/data/huggingface"
    assert embedder.inference_concurrency == 3


def test_explicit_cache_dir_setting_wins_over_data_dir():
    embedder = MiniLMEmbedder.from_settings(
        _settings(embedding_cache_dir="/elsewhere"),
        model_factory=CountingFactory(),
    )
    assert embedder.cache_dir == "/elsewhere"


def test_hf_home_env_wins_over_data_dir_derivation(monkeypatch):
    monkeypatch.setenv("HF_HOME", "/hf-home")
    embedder = MiniLMEmbedder.from_settings(
        _settings(), model_factory=CountingFactory()
    )
    assert embedder.cache_dir is None  # library default (env) applies


def test_torch_thread_resolution(monkeypatch):
    embedder = _embedder()

    monkeypatch.setattr("os.sched_getaffinity", lambda pid: set(range(16)))
    assert embedder._resolve_torch_threads() == 4
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: {0})
    assert embedder._resolve_torch_threads() == 1
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: {0, 1})
    assert embedder._resolve_torch_threads() == 2

    explicit = _embedder(torch_threads=3)
    assert explicit._resolve_torch_threads() == 3


def test_pickle_drops_model_and_close_evicts_shared_entry():
    embedder = _embedder()
    loaded = embedder.model

    restored = pickle.loads(pickle.dumps(embedder))
    assert restored._model is None
    # Same process: the shared entry is reused without a new factory call.
    assert restored.model is loaded

    embedder.close()
    assert embedder.is_loaded is False
    # The shared entry is gone (a fresh instance would have to reload), even
    # though the restored instance still holds its own reference until closed.
    assert _embedder().is_loaded is False
    restored.close()
    assert restored.is_loaded is False
    # Closed is terminal for an instance: no reinitialization through it.
    with pytest.raises(IngestionError) as excinfo:
        _ = restored.model
    assert excinfo.value.code == "embedding_closed"
    assert _embedder().model is not loaded
    assert len(embedder.model_factory.calls) == 1


def _child_loads_twice(conn) -> None:
    factory = CountingFactory()
    embedder = MiniLMEmbedder(
        revision=REV_A,
        index_version="child",
        model_factory=factory,
    )
    embedder.embed_query("child query")
    embedder.embed_query("child again")
    conn.send(len(factory.calls))
    conn.close()


def test_close_before_delayed_warm_thread_prevents_initialization():
    factory = CountingFactory()
    embedder = _embedder(factory)
    gate = threading.Event()
    errors: list[BaseException] = []

    def delayed_use() -> None:
        gate.wait(10)
        try:
            embedder.embed_query("what dropout?")
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    thread = threading.Thread(target=delayed_use, daemon=True)
    thread.start()
    embedder.close()
    gate.set()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert len(errors) == 1
    assert getattr(errors[0], "code", None) == "embedding_closed"
    assert factory.calls == []  # no initialization after close
    assert embedder.is_loaded is False
    assert embedder.load_state()["closed"] is True


def test_close_during_load_evicts_and_prevents_reload():
    factory = CountingFactory(delay=0.5)
    embedder = _embedder(factory)
    outcome: dict = {}

    def loading_use() -> None:
        try:
            outcome["vector"] = embedder.embed_query("what dropout?")
        except BaseException as exc:  # noqa: BLE001 - asserted below
            outcome["error"] = exc

    thread = threading.Thread(target=loading_use, daemon=True)
    thread.start()
    # Deterministically wait until the load is in progress inside the factory.
    deadline = time.monotonic() + 10
    while not factory.calls and time.monotonic() < deadline:
        time.sleep(0.01)
    assert factory.calls

    close_started = time.perf_counter()
    embedder.close()  # must not wait for the 0.5s load to finish
    close_elapsed = time.perf_counter() - close_started
    thread.join(timeout=10)

    assert close_elapsed < 0.3
    assert not thread.is_alive()
    assert len(factory.calls) == 1  # only the load that was already running
    assert embedder.is_loaded is False
    assert embedder.load_state()["closed"] is True
    # The finished load could not publish into the closed embedder.
    assert getattr(outcome.get("error"), "code", None) == "embedding_closed"
    assert "vector" not in outcome

    with pytest.raises(IngestionError) as excinfo:
        embedder.embed_query("what dropout?")
    assert excinfo.value.code == "embedding_closed"
    assert len(factory.calls) == 1  # still no reinitialization after close


def test_warm_up_after_close_raises_without_loading():
    factory = CountingFactory()
    embedder = _embedder(factory)
    embedder.close()

    with pytest.raises(IngestionError) as excinfo:
        embedder.warm_up()
    assert excinfo.value.code == "embedding_closed"
    assert factory.calls == []


def test_missing_cache_dir_is_created_before_load(tmp_path):
    factory = CountingFactory()
    cache_dir = tmp_path / "nested" / "hf"
    embedder = _embedder(factory, cache_dir=str(cache_dir))

    _ = embedder.model

    assert cache_dir.is_dir()
    assert factory.calls[0]["cache_folder"] == str(cache_dir)
    # The writability probe file was cleaned up after itself.
    assert list(cache_dir.iterdir()) == []


def test_unusable_cache_dir_fails_with_actionable_hint(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    factory = CountingFactory()
    embedder = _embedder(factory, cache_dir=str(blocker / "hf"))

    with pytest.raises(IngestionError) as excinfo:
        _ = embedder.model

    assert excinfo.value.code == "embedding_failed"
    assert excinfo.value.details["cache_dir"] == str(blocker / "hf")
    assert "DATA_DIR" in excinfo.value.details["hint"]
    assert factory.calls == []


def test_model_getter_racing_close_never_returns_none():
    embedder = _embedder()
    loaded = embedder.model
    barrier = threading.Barrier(2)
    results: list = []
    errors: list[BaseException] = []

    def getter() -> None:
        barrier.wait(timeout=10)
        for _ in range(100_000):
            try:
                results.append(embedder.model)
            except BaseException as exc:  # noqa: BLE001 - asserted below
                errors.append(exc)
                return

    def closer() -> None:
        barrier.wait(timeout=10)
        embedder.close()

    getter_thread = threading.Thread(target=getter, daemon=True)
    closer_thread = threading.Thread(target=closer, daemon=True)
    getter_thread.start()
    closer_thread.start()
    getter_thread.join(timeout=30)
    closer_thread.join(timeout=30)

    assert not getter_thread.is_alive() and not closer_thread.is_alive()
    assert results or errors
    assert all(result is loaded for result in results)
    assert all(getattr(error, "code", None) == "embedding_closed" for error in errors)
    with pytest.raises(IngestionError) as excinfo:
        _ = embedder.model
    assert excinfo.value.code == "embedding_closed"


def test_active_inference_retains_model_reference_across_close():
    factory = CountingFactory()
    embedder = _embedder(factory)
    _ = embedder.model  # load without blocking in encode
    factory.model.encode_started = threading.Event()
    factory.model.encode_release = threading.Event()
    outcome: dict = {}

    def run_query() -> None:
        try:
            outcome["vector"] = embedder.embed_query("what dropout?")
        except BaseException as exc:  # noqa: BLE001 - asserted below
            outcome["error"] = exc

    thread = threading.Thread(target=run_query, daemon=True)
    thread.start()
    assert factory.model.encode_started.wait(10)  # inference in flight

    embedder.close()  # returns immediately; the in-flight encode keeps its ref
    assert embedder.load_state()["closed"] is True

    factory.model.encode_release.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert "error" not in outcome
    assert len(outcome["vector"]) == 384
    with pytest.raises(IngestionError):
        embedder.embed_query("what dropout?")


def test_readonly_cache_dir_is_rejected_before_loading(tmp_path):
    import os

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("read-only directories are still writable for root")
    cache_dir = tmp_path / "readonly-cache"
    cache_dir.mkdir()
    cache_dir.chmod(0o500)
    factory = CountingFactory()
    embedder = _embedder(factory, cache_dir=str(cache_dir))
    try:
        with pytest.raises(IngestionError) as excinfo:
            _ = embedder.model
    finally:
        cache_dir.chmod(0o700)

    assert excinfo.value.code == "embedding_failed"
    assert excinfo.value.details["cause"] == "PermissionError"


def test_readonly_mount_error_is_actionable_even_when_running_as_root(
    tmp_path, monkeypatch
):
    import errno
    import tempfile

    cache_dir = tmp_path / "mounted-readonly-cache"
    cache_dir.mkdir()
    factory = CountingFactory()

    def fail_probe(*args, **kwargs):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(tempfile, "mkstemp", fail_probe)
    embedder = _embedder(factory, cache_dir=str(cache_dir))

    with pytest.raises(IngestionError) as excinfo:
        _ = embedder.model

    assert excinfo.value.code == "embedding_failed"
    assert excinfo.value.details["cache_dir"] == str(cache_dir)
    assert excinfo.value.details["cause"] == "OSError"
    assert "writable directory" in excinfo.value.details["hint"]
    assert factory.calls == []
    assert excinfo.value.details["cache_dir"] == str(cache_dir)
    assert "DATA_DIR" in excinfo.value.details["hint"]
    assert factory.calls == []


def test_child_process_loads_its_own_model_once():
    parent_factory = CountingFactory()
    parent = _embedder(parent_factory)
    _ = parent.model
    assert len(parent_factory.calls) == 1

    context = multiprocessing.get_context("forkserver")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child_loads_twice, args=(sender,))
    process.start()
    sender.close()
    try:
        assert receiver.recv() == 1  # child loaded once, in its own process
    finally:
        receiver.close()
        process.join(timeout=60)
        exitcode = process.exitcode
        process.close()
    assert exitcode == 0
    assert len(parent_factory.calls) == 1


def test_build_services_shares_one_embedder_across_paths():
    from app.config import Settings

    from rag.services import build_services

    factory = CountingFactory()
    embedder = _embedder(factory)
    services = build_services(
        Settings(
            database_url="sqlite://",
            rag_services_factory="",
            llm_provider="mock",
        ),
        session_factory=lambda: None,
        embedder=embedder,
    )

    assert services.ingestion.embedder is embedder
    assert services.retriever.embedder is embedder
    # Ingestion chunking uses the shared embedder's exact tokenizer.
    assert services.ingestion.token_counter("one two three") == 3
    # Ask context budgeting uses the same exact tokenizer (three words plus
    # [CLS]/[SEP]), not the character-based approximation (which returns 3).
    assert services.context_builder.token_counter("one two three") == 5
    assert len(embedder.embed_query("what dropout?")) == 384
    assert len(factory.calls) == 1


def test_repeated_pipeline_ingestions_reuse_the_model(tmp_path):
    from rag.tests.test_pipeline import _client, _pipeline, _request

    factory = CountingFactory()
    embedder = _embedder(factory)
    pipeline = _pipeline(embedder, _client())

    first = pipeline.process(_request(tmp_path))
    second = pipeline.process(_request(tmp_path))

    assert first.chunks and second.chunks
    assert all(len(draft.embedding) == 384 for draft in first.chunks)
    assert len(factory.calls) == 1
    assert embedder.load_state()["load_count"] == 1


def test_dimensions_normalization_and_query_document_consistency():
    embedder = _embedder()

    document = embedder.embed_documents(["same text"])[0]
    query = embedder.embed_query("same text")

    assert len(document) == 384
    assert document == query
    norm = sum(value * value for value in document) ** 0.5
    assert abs(norm - 1.0) < 1e-9
