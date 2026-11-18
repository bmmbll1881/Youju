"""摄取准备阶段：仅为检索叶块生成向量。"""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.support import FakeEmbedding, make_dependencies, make_settings
from youju.domain.pipeline import IngestionPipeline
from youju.ports import ChunkDraft, SourceRef

pytestmark = pytest.mark.unit


async def test_prepare_rejects_parent_only_drafts(monkeypatch):
    parent = ChunkDraft(
        text="parent", ordinal=0, document_id="d", source=SourceRef("d", "a.md"), level="parent"
    )
    monkeypatch.setattr("youju.domain.pipeline.chunk_blocks", lambda *args, **kwargs: [parent])
    embedding = FakeEmbedding(16)
    deps = make_dependencies(make_settings(), embedding=embedding)
    try:
        with pytest.raises(ValueError, match="没有可嵌入的非父块"):
            await IngestionPipeline(deps)._prepare("d", "a.md", b"parent")
        assert embedding.calls == []
    finally:
        await deps.models.aclose()
        await deps.store.aclose()
        await deps.cache.aclose()


async def test_prepare_aligns_parent_none_and_leaf_vectors(monkeypatch):
    parent = ChunkDraft(
        text="parent", ordinal=0, document_id="d", source=SourceRef("d", "a.md"), level="parent"
    )
    child = replace(parent, text="child", ordinal=1, level="child", parent_id=parent.chunk_id)
    drafts = [parent, child]
    monkeypatch.setattr("youju.domain.pipeline.chunk_blocks", lambda *args, **kwargs: drafts)
    embedding = FakeEmbedding(16)
    deps = make_dependencies(make_settings(), embedding=embedding)
    try:
        actual_drafts, vectors, dimension = await IngestionPipeline(deps)._prepare(
            "d", "a.md", b"parent"
        )
        assert actual_drafts == drafts
        assert vectors[0] is None
        assert vectors[1] is not None and len(vectors[1]) == dimension == 16
        assert embedding.calls == [["child"]]
    finally:
        await deps.models.aclose()
        await deps.store.aclose()
        await deps.cache.aclose()
