"""适配器契约：增量索引（同向量空间局部 upsert，换模型才全量重建）。"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from tests.support import (
    DOC_A,
    DOC_B,
    FakeEmbedding,
    make_dependencies,
    make_settings,
    parse_drafts,
    search,
    seed_active_index,
    unique,
)
from youju.domain.pipeline import IngestionPipeline
from youju.ports import DimensionMismatch

pytestmark = pytest.mark.adapter


async def _chunk_count(store, context, index_id: str) -> int:
    async with store.tenant_session(context) as session:
        value = (
            await session.execute(
                text("SELECT chunk_count FROM index_versions WHERE id = :idx"),
                {"idx": index_id},
            )
        ).scalar_one()
    return int(value)


def _deps(settings, store, cache):
    return make_dependencies(settings, store=store, cache=cache, embedding=FakeEmbedding(16))


async def test_active_index_version_is_none_for_empty_kb(store, tenant, kb_id):
    assert await store.active_index_version(tenant.context, kb_id) is None


async def test_first_rebuild_then_incremental_upsert_keeps_both_documents(
    store, cache, tenant, kb_id, db_settings
):
    deps = _deps(db_settings, store, cache)
    ingestion = IngestionPipeline(deps)
    try:
        first = await ingestion.ingest(tenant.context, kb_id, "a.md", DOC_A.encode())
        second = await ingestion.ingest(tenant.context, kb_id, "b.md", DOC_B.encode())
    finally:
        await deps.models.aclose()

    assert first["mode"] == "rebuild"
    assert second["mode"] == "incremental"
    assert second["index_version_id"] == first["index_version_id"]
    assert second["document_count"] == 2

    active = await store.active_index_version(tenant.context, kb_id)
    assert active is not None
    assert str(active["id"]) == first["index_version_id"]
    assert (
        await _chunk_count(store, tenant.context, first["index_version_id"])
        == second["chunk_count"]
    )

    results = await search(store, tenant.context, kb_id, "营业收入", top_k=50)
    texts = " ".join(item.text for item in results)
    assert "甲文档" in texts and "乙文档" in texts


async def test_reimport_same_document_is_idempotent(store, cache, tenant, kb_id, db_settings):
    deps = _deps(db_settings, store, cache)
    ingestion = IngestionPipeline(deps)
    try:
        first = await ingestion.ingest(tenant.context, kb_id, "a.md", DOC_A.encode())
        before = await _chunk_count(store, tenant.context, first["index_version_id"])
        again = await ingestion.ingest(tenant.context, kb_id, "a.md", DOC_A.encode())
        after = await _chunk_count(store, tenant.context, first["index_version_id"])
    finally:
        await deps.models.aclose()

    assert again["document_id"] == first["document_id"]
    assert again["mode"] == "incremental"
    assert again["document_count"] == 1
    assert before == after


async def test_model_change_triggers_full_rebuild(store, cache, tenant, kb_id):
    settings_a = make_settings(
        embedding_model="model-a", child_target_chars=300, parent_target_chars=0
    )
    settings_b = make_settings(
        embedding_model="model-b", child_target_chars=300, parent_target_chars=0
    )
    deps_a = _deps(settings_a, store, cache)
    deps_b = _deps(settings_b, store, cache)
    try:
        first = await IngestionPipeline(deps_a).ingest(
            tenant.context, kb_id, "a.md", DOC_A.encode()
        )
        second = await IngestionPipeline(deps_b).ingest(
            tenant.context, kb_id, "b.md", DOC_B.encode()
        )
    finally:
        await deps_a.models.aclose()
        await deps_b.models.aclose()

    assert first["mode"] == "rebuild"
    assert second["mode"] == "rebuild"
    assert second["index_version_id"] != first["index_version_id"]
    assert second["document_count"] == 2

    active = await store.active_index_version(tenant.context, kb_id)
    assert active is not None
    assert str(active["embedding_model"]).endswith("model-b")
    results = await search(store, tenant.context, kb_id, "营业收入", top_k=50)
    texts = " ".join(item.text for item in results)
    assert "甲文档" in texts and "乙文档" in texts, "换模型重建后旧文档不能丢"


async def test_publish_document_chunks_validates_dimension(store, tenant, kb_id):
    saved = await store.save_document(tenant.context, kb_id, "a.md", DOC_A.encode(), 0)
    drafts = await parse_drafts(DOC_A.encode(), "a.md", saved["document_id"], target_chars=300)
    index_id, _ = await seed_active_index(store, tenant, kb_id, drafts)
    with pytest.raises(DimensionMismatch, match="写入向量"):
        await store.publish_document_chunks(
            tenant.context,
            index_id,
            saved["document_id"],
            "a.md",
            [(drafts[0], [0.1] * 7)],
        )


async def test_other_tenant_cannot_see_active_index(store, kb_id):
    other = await store.bootstrap(unique("tenant"), unique("key"))
    assert await store.active_index_version(other, kb_id) is None
