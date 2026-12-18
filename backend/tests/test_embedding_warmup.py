"""FastAPI lifespan embedding warm-up tests (controlled doubles, no model)."""

from __future__ import annotations

import logging
import threading
import time
import uuid

import numpy as np
from fastapi.testclient import TestClient
from rag.embeddings import MiniLMEmbedder

from app.main import create_app


class FakeWarmableEmbedder:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.warm_calls = 0
        self.close_calls = 0
        self.warmed = threading.Event()
        self.closed = threading.Event()

    def warm_up(self):
        self.warm_calls += 1
        self.warmed.set()
        if self.fail:
            raise RuntimeError("warm-up boom")
        return 0.01

    def close(self):
        self.close_calls += 1
        self.closed.set()


class BlockingWarmableEmbedder:
    """Warm-up that stays in flight until released by the test."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.warm_done = threading.Event()
        self.closed = False
        self.close_calls = 0

    def warm_up(self):
        self.started.set()
        self.release.wait(30)
        self.warm_done.set()
        return 0.01

    def close(self):
        self.close_calls += 1
        self.closed = True


class _BlockingModelFactory:
    """Factory that remains blocked until the test releases it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()

    def __call__(self, model_name, *, revision, device, cache_folder):
        self.started.set()
        self.release.wait()
        self.returned.set()
        return _WarmupModel()


class _WarmupTokenizer:
    def __call__(self, text, *, add_special_tokens, truncation):
        ids = [1]
        return {"input_ids": [101, *ids, 102] if add_special_tokens else ids}


class _WarmupModel:
    tokenizer = _WarmupTokenizer()

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 384), dtype="float32")


def _app(settings, bundle, factory, embedder):
    # The same embedder backs ingestion and retrieval, as in production.
    bundle.ingestion.embedder = embedder
    bundle.retriever.embedder = embedder
    return create_app(
        settings=settings,
        services=bundle.app_services(),
        session_factory=factory,
    )


def test_startup_warms_embedding_model_once_and_closes_on_shutdown(
    settings, bundle, db
):
    _, factory = db
    embedder = FakeWarmableEmbedder()
    application = _app(settings, bundle, factory, embedder)

    with TestClient(application) as client:
        assert embedder.warmed.wait(5)
        assert client.get("/api/v1/health").status_code == 200

    assert embedder.warm_calls == 1  # deduped across ingestion + retriever
    assert embedder.closed.is_set()
    assert embedder.close_calls == 1


def test_shutdown_waits_for_inflight_warm_up(settings, bundle, db):
    _, factory = db
    embedder = BlockingWarmableEmbedder()
    application = _app(settings, bundle, factory, embedder)

    with TestClient(application) as client:
        assert embedder.started.wait(5)
        assert client.get("/api/v1/health").status_code == 200
        # Release the blocked warm-up shortly after shutdown begins; the
        # lifespan must not return before the thread has unwound.
        threading.Timer(0.5, embedder.release.set).start()

    assert embedder.warm_done.is_set()
    assert embedder.closed is True
    assert embedder.close_calls == 1


def test_shutdown_timeout_when_warm_up_stalled(settings, bundle, db, monkeypatch):
    import time

    import app.main as main_module

    monkeypatch.setattr(main_module, "_WARMUP_JOIN_TIMEOUT_SECONDS", 0.2)

    _, factory = db
    embedder = BlockingWarmableEmbedder()
    application = _app(settings, bundle, factory, embedder)

    started = time.perf_counter()
    with TestClient(application) as client:
        assert embedder.started.wait(5)
        assert client.get("/api/v1/health").status_code == 200
    elapsed = time.perf_counter() - started

    # Shutdown returned on the bounded join despite the stalled warm-up;
    # close() had already marked the embedder closed, so the abandoned
    # thread cannot initialize a model afterwards.
    assert elapsed < 5
    assert embedder.closed is True
    assert not embedder.warm_done.is_set()
    embedder.release.set()


def test_shutdown_is_bounded_during_blocked_model_factory_and_discards_result(
    settings, bundle, db, monkeypatch
):
    import app.main as main_module

    monkeypatch.setattr(main_module, "_WARMUP_JOIN_TIMEOUT_SECONDS", 0.2)
    _, factory = db
    model_factory = _BlockingModelFactory()
    embedder = MiniLMEmbedder(
        revision=uuid.uuid4().hex + "a" * 8,
        index_version="blocked-warmup-test",
        model_factory=model_factory,
    )
    application = _app(settings, bundle, factory, embedder)
    warmup_unwound = threading.Event()
    actual_run_warm_up = main_module._run_warm_up

    def observe_warm_up(component):
        try:
            actual_run_warm_up(component)
        finally:
            warmup_unwound.set()

    monkeypatch.setattr(main_module, "_run_warm_up", observe_warm_up)

    started = time.perf_counter()
    with TestClient(application) as client:
        assert model_factory.started.wait(5)
        assert client.get("/api/v1/health").status_code == 200
    shutdown_elapsed = time.perf_counter() - started

    assert shutdown_elapsed < 5
    assert embedder.load_state()["closed"] is True
    assert embedder.load_state()["loaded"] is False
    assert not warmup_unwound.is_set()  # still blocked in the factory

    # The factory completes after lifespan shutdown. Its result must not be
    # inserted in the process cache or made available through this embedder.
    model_factory.release.set()
    assert model_factory.returned.wait(5)
    assert warmup_unwound.wait(5)
    assert embedder.load_state()["closed"] is True
    assert embedder.load_state()["loaded"] is False
    assert embedder.load_state()["load_count"] == 0


def test_warm_up_failure_does_not_fail_startup(settings, bundle, db, caplog):
    _, factory = db
    embedder = FakeWarmableEmbedder(fail=True)
    application = _app(settings, bundle, factory, embedder)

    with caplog.at_level(logging.ERROR, logger="trail"):
        with TestClient(application) as client:
            assert embedder.warmed.wait(5)
            assert client.get("/api/v1/health").status_code == 200

    assert "warm-up failed" in caplog.text


def test_warm_up_can_be_disabled(settings, bundle, db):
    _, factory = db
    settings.embedding_warm_up = False
    embedder = FakeWarmableEmbedder()
    application = _app(settings, bundle, factory, embedder)

    with TestClient(application) as client:
        assert client.get("/api/v1/health").status_code == 200
        assert not embedder.warmed.wait(0.3)

    assert embedder.warm_calls == 0
