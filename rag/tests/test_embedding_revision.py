"""Embedding revision pinning tests (no model is loaded)."""

from __future__ import annotations

import pytest

from rag.embeddings import (
    MINILM_MODEL_REVISION,
    MiniLMEmbedder,
    revision_problem,
)


def test_backend_and_rag_revision_constants_match():
    from app.config import MINILM_EMBEDDING_REVISION

    # The backend cannot import rag, so the constant is duplicated; this test
    # keeps the two copies from drifting.
    assert MINILM_EMBEDDING_REVISION == MINILM_MODEL_REVISION


def test_pinned_revision_is_immutable():
    assert revision_problem(MINILM_MODEL_REVISION) is None


@pytest.mark.parametrize("branch", ["main", "master", "HEAD", "latest", "dev"])
def test_branch_revisions_are_rejected(branch):
    assert revision_problem(branch) == "embedding_revision_mutable"


@pytest.mark.parametrize("revision", ["", "unknown", "   "])
def test_unset_revisions_are_rejected(revision):
    assert revision_problem(revision) == "embedding_revision_unset"


@pytest.mark.parametrize("revision", ["v1.0", "refs/pr/1", "abc123"])
def test_non_commit_revisions_are_rejected(revision):
    assert revision_problem(revision) == "embedding_revision_not_immutable"


def test_mutable_revision_is_rejected_before_loading():
    from app.interfaces import IngestionError

    embedder = MiniLMEmbedder(revision="main")
    with pytest.raises(IngestionError) as excinfo:
        _ = embedder.model
    assert excinfo.value.code == "embedding_revision_mutable"
