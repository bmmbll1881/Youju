"""适配器契约：真实 PostgreSQL + pgvector、RLS、按模型分表、原件 blob。"""

from __future__ import annotations

import hashlib
import uuid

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
    text_vector,
    unique,
)
from youju.adapters.postgres import chunk_table_name
from youju.domain.pipeline import IngestionPipeline
from youju.ports import DimensionMismatch

pytestmark = pytest.mark.adapter


async def test_ping_and_bootstrap_credentials(store, tenant):
    assert await store.ping() is True
    resolved = await store.resolve_api_key(tenant.api_key)
    assert resolved is not None
    assert resolved.tenant_id == tenant.context.tenant_id
    assert await store.resolve_api_key("never-issued") is None

    async with store._engine.connect() as connection:
        rows = (
            (
                await connection.execute(
                    text("SELECT key_hash FROM api_keys WHERE label = :label"),
                    {"label": "bootstrap"},
                )
            )
            .mappings()
            .all()
        )
    # API Key 只存哈希，不存明文
    assert rows  # 至少有一条 bootstrap 记录
    assert all(row["key_hash"] != tenant.api_key for row in rows)


async def test_knowledge_base_creation_is_idempotent(store, tenant):
    name = unique("kb")
    first = await store.create_knowledge_base(tenant.context, name)
    second = await store.create_knowledge_base(tenant.context, name)
    assert first == second


async def test_save_document_deduplicates_original_bytes(store, tenant, kb_id):
    content = b"\x00\x01binary\xfforiginal"
    digest = hashlib.sha256(content).hexdigest()
    first = await store.save_document(tenant.context, kb_id, "a.bin", content, 0)
    second = await store.save_document(tenant.context, kb_id, "a.bin", content, 0)

    assert first["document_id"] == second["document_id"]
    assert first["content_sha256"] == digest
    assert first["size_bytes"] == len(content)
    assert await store.get_document_bytes(tenant.context, digest) == content

    meta = await store.get_document(tenant.context, first["document_id"])
    assert meta is not None
    assert meta["filename"] == "a.bin"
    assert meta["content_sha256"] == digest

    # document_blobs 启用 FORCE RLS，查询必须在租户上下文内，否则连自己也读不到。
    async with store.tenant_session(tenant.context) as session:
        count = (
            await session.execute(
                text("SELECT COUNT(*) FROM document_blobs WHERE sha256 = :sha"),
                {"sha": digest},
            )
        ).scalar_one()
    assert count == 1


async def test_rls_isolates_documents_blobs_and_runs(store, tenant, kb_id):
    content = b"tenant-private-content"
    saved = await store.save_document(tenant.context, kb_id, "private.md", content, 0)
    other_key = unique("other-key")
    other = await store.bootstrap(unique("other"), other_key)

    assert await store.get_document(other, saved["document_id"]) is None
    with pytest.raises(FileNotFoundError):
        await store.get_document_bytes(other, saved["content_sha256"])

    # 完全不设置 app.tenant_id 时，FORCE RLS 让非超管应用角色一行也读不到
    async with store._engine.connect() as connection:
        visible = (
            await connection.execute(text("SELECT COUNT(*) FROM document_blobs"))
        ).scalar_one()
    assert visible == 0


async def test_chunk_table_name_is_stable_and_dimension_specific(store):
    name = chunk_table_name("ollama:model-a", 1024)
    assert name == chunk_table_name("ollama:model-a", 1024)
    assert name != chunk_table_name("ollama:model-a", 768)
    assert name != chunk_table_name("openai-compatible:model-a", 1024)

    table_7 = await store.ensure_chunk_table("test:7dim", 7)
    table_8 = await store.ensure_chunk_table("test:8dim", 8)
    assert table_7 != table_8

    async with store._engine.connect() as connection:
        column_type = (
            await connection.execute(
                text(
                    "SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
                    "WHERE a.attrelid = CAST(:t AS regclass) AND a.attname = 'embedding'"
                ),
                {"t": table_7},
            )
        ).scalar_one()
        registered = (
            await connection.execute(
                text("SELECT embedding_dim FROM chunk_tables WHERE table_name = :t"),
                {"t": table_7},
            )
        ).scalar_one()
        policies = (
            await connection.execute(
                text("SELECT relforcerowsecurity FROM pg_class WHERE relname = :t"),
                {"t": table_7},
            )
        ).scalar_one()
    assert column_type == "vector(7)"
    assert registered == 7
    assert policies is True  # FORCE RLS：owner 也不能绕过


async def test_index_version_write_activate_and_hybrid_search(store, tenant, kb_id):
    saved = await store.save_document(tenant.context, kb_id, "report.md", DOC_A.encode(), 0)
    drafts = await parse_drafts(DOC_A.encode(), "report.md", saved["document_id"])
    assert drafts
    index_id, count = await seed_active_index(store, tenant, kb_id, drafts)
    assert count == len(drafts)

    results = await search(store, tenant.context, kb_id, "营业收入")
    assert results
    assert all(item.citation_id.startswith("S") for item in results)
    assert all(item.source.document_id == saved["document_id"] for item in results)
    assert all(item.source.char_end >= item.source.char_start for item in results)
    assert any("营业收入" in item.text for item in results)


async def test_activate_empty_index_is_rejected(store, tenant, kb_id):
    index_id = await store.create_index_version(tenant.context, kb_id, "test:16dim", 16)
    with pytest.raises(ValueError, match="没有块"):
        await store.activate_index(tenant.context, index_id, kb_id)


async def test_dimension_mismatch_on_write_and_query(store, tenant, kb_id):
    saved = await store.save_document(tenant.context, kb_id, "report.md", DOC_A.encode(), 0)
    drafts = await parse_drafts(DOC_A.encode(), "report.md", saved["document_id"])
    index_id = await store.create_index_version(tenant.context, kb_id, "test:16dim", 16)
    pairs = list(zip(drafts, [text_vector(d.text, 7) for d in drafts], strict=True))
    with pytest.raises(DimensionMismatch, match="写入向量"):
        await store.replace_chunks(tenant.context, index_id, pairs)

    good = list(zip(drafts, [text_vector(d.text, 16) for d in drafts], strict=True))
    await store.replace_chunks(tenant.context, index_id, good)
    await store.activate_index(tenant.context, index_id, kb_id)
    with pytest.raises(DimensionMismatch, match="查询向量"):
        await search(store, tenant.context, kb_id, "q", top_k=5, dimensions=7)


async def test_multiple_documents_remain_in_active_index(store, cache, tenant, kb_id, db_settings):
    """导入第二份文档后，两份文档的块都必须在激活索引里可检索。"""
    deps = make_dependencies(db_settings, store=store, cache=cache, embedding=FakeEmbedding(16))
    try:
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", DOC_A.encode())
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "b.md", DOC_B.encode())
    finally:
        await deps.models.aclose()

    results = await search(store, tenant.context, kb_id, "营业收入", top_k=50)
    texts = " ".join(item.text for item in results)
    assert "营业收入" in texts
    assert "甲文档" in texts, "第一份文档的块在第二次导入后丢失"
    assert "乙文档" in texts


async def test_run_and_audit_are_tenant_scoped(store, tenant, kb_id):
    from youju.ports import RunRecord

    run_id = await store.save_run(
        tenant.context,
        RunRecord(
            question="q",
            route="abstain",
            answer=None,
            citations=[],
            evidence=[],
            failure_type="no_evidence",
            reason="none",
            trace_id="trace-1",
            latency_ms=1,
            usage={},
            kb_id=kb_id,
        ),
    )
    assert uuid.UUID(run_id)
    record = await store.get_run(tenant.context, run_id)
    assert record is not None
    assert str(record["trace_id"]) == "trace-1"

    other = await store.bootstrap(unique("other"), unique("key"))
    assert await store.get_run(other, run_id) is None


async def test_production_settings_are_not_required_for_tests():
    settings = make_settings()
    assert settings.environment == "dev"
    assert settings.embedding_dimensions == 0


async def test_model_identity_mismatch_is_rejected_even_with_same_dimension(store, tenant, kb_id):
    """维度相同但模型不同 → 拒绝。向量空间不可比，比维度检查更根本。"""
    from youju.ports import ModelIdentityMismatch

    saved = await store.save_document(tenant.context, kb_id, "report.md", DOC_A.encode(), 0)
    drafts = await parse_drafts(DOC_A.encode(), "report.md", saved["document_id"])
    await seed_active_index(store, tenant, kb_id, drafts)

    # 同维度、同向量能查到
    assert await search(store, tenant.context, kb_id, "营业收入", embedding_model="test:16dim")
    with pytest.raises(ModelIdentityMismatch, match="test:other"):
        await search(store, tenant.context, kb_id, "营业收入", embedding_model="test:other")


async def test_runtime_role_is_restricted_so_rls_actually_applies(store, tenant, kb_id):
    """部署姿势校验：应用角色不能是 superuser，也不能带 BYPASSRLS。

    superuser 会绕过 RLS（连 FORCE 都拦不住），一旦部署时误用 owner 账号，
    多租户隔离就只剩「代码里记得加 WHERE」，那就不是隔离了。
    """
    from sqlalchemy import text

    async with store._engine.connect() as connection:
        role, is_super, bypass = (
            await connection.execute(
                text(
                    "SELECT current_user, rolsuper, rolbypassrls "
                    "FROM pg_roles WHERE rolname = current_user"
                )
            )
        ).one()
        visible_without_tenant = (
            await connection.execute(text("SELECT COUNT(*) FROM documents"))
        ).scalar_one()
    assert role == "youju_app"
    assert is_super is False, "应用角色不能是 superuser"
    assert bypass is False, "应用角色不能带 BYPASSRLS"
    assert visible_without_tenant == 0, "未设置租户上下文时必须一行也读不到"
