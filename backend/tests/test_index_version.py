from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings, build_index_version

BASE = {
    "embedding_model": "all-MiniLM-L6-v2",
    "embedding_revision": "rev-1",
    "embedding_dim": 384,
    "embedding_normalized": True,
    "chunking_version": "v1",
    "text_normalization_version": "v1",
    "embedding_input_policy": "plain-text",
}


def test_build_index_version_includes_all_contract_fields():
    version = build_index_version(**BASE)
    assert "all-MiniLM-L6-v2" in version
    assert "__rev-rev-1" in version
    assert "__dim384" in version
    assert "__norm-true" in version
    assert "__chunk-v1" in version
    assert "__textnorm-v1" in version
    assert "__input-plain-text" in version


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_model", "other-model"),
        ("embedding_revision", "rev-2"),
        ("embedding_dim", 768),
        ("embedding_normalized", False),
        ("chunking_version", "v2"),
        ("text_normalization_version", "v2"),
        ("embedding_input_policy", "title-plus-text"),
    ],
)
def test_index_version_changes_when_any_input_changes(field, value):
    changed = dict(BASE)
    changed[field] = value
    assert build_index_version(**changed) != build_index_version(**BASE)


def test_settings_uses_derived_index_version_by_default():
    settings = Settings(index_version_override=None)
    assert settings.index_version == build_index_version(
        embedding_model=settings.embedding_model,
        embedding_revision=settings.embedding_revision,
        embedding_dim=settings.embedding_dim,
        embedding_normalized=settings.embedding_normalized,
        chunking_version=settings.chunking_version,
        text_normalization_version=settings.text_normalization_version,
        embedding_input_policy=settings.embedding_input_policy,
    )


def test_settings_index_version_override():
    settings = Settings(index_version_override="pinned-version")
    assert settings.index_version == "pinned-version"


def test_index_version_override_wins_over_every_derived_input():
    # Operational contract: while an override is pinned, changing any derived
    # input (chunking version included) does NOT change index_version, so
    # stored indexes are not invalidated by a chunking/embedding change
    # alone. Operators must rotate the override (or unset it) themselves.
    pinned_v2 = Settings(
        index_version_override="pinned-version",
        chunking_version="v2",
        embedding_revision="rev-1",
    )
    pinned_v4_other = Settings(
        index_version_override="pinned-version",
        chunking_version="v4",
        embedding_revision="rev-2",
        embedding_input_policy="section-context",
    )
    assert pinned_v2.index_version == pinned_v4_other.index_version == "pinned-version"
    # Without the pin the same chunking change does invalidate.
    assert (
        Settings(chunking_version="v2").index_version
        != Settings(chunking_version="v4").index_version
    )


def test_changing_index_version_override_invalidates():
    before = Settings(index_version_override="release-1")
    after = Settings(index_version_override="release-2")
    assert before.index_version != after.index_version


def test_empty_index_version_override_falls_back_to_derived():
    settings = Settings(index_version_override="")
    assert settings.index_version == build_index_version(
        embedding_model=settings.embedding_model,
        embedding_revision=settings.embedding_revision,
        embedding_dim=settings.embedding_dim,
        embedding_normalized=settings.embedding_normalized,
        chunking_version=settings.chunking_version,
        text_normalization_version=settings.text_normalization_version,
        embedding_input_policy=settings.embedding_input_policy,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_dim", 768),
        ("embedding_model", "other-model"),
    ],
)
def test_settings_rejects_non_minilm_embedding_configuration(field, value):
    with pytest.raises(ValidationError):
        Settings(**{field: value})
