"""E2E：文档更新的原子性——失败不留空窗，旧版本服务到切换完成。

旧实现把「删旧文档/旧块/旧倒排」放在解析与嵌入**之前**，一旦新文件解析失败或模型超时：
旧索引没了、新内容没就绪、内容代数没动（缓存继续命中旧答案）、历史证据里的
document_id 也回取不到原件。四条问题会同时发生，而这四件事本该互斥。
"""

from __future__ import annotations

import asyncio

import pytest
from sqlalchemy import text

from tests.support import FakeEmbedding, ScriptedChat, make_dependencies, make_settings
from youju.adapters.models import ModelError
from youju.domain.pipeline import IngestionPipeline, QAPipeline
from youju.ports import UpstreamError

pytestmark = pytest.mark.e2e

QUESTION = "2025 年第三季度营业收入是多少？"
V1 = "# 经营数据\n\n2025 年第三季度营业收入为 100 万元。\n"
V2 = "# 经营数据\n\n2025 年第三季度营业收入为 777 万元。\n"


def _deps(store, cache, *, embedding=None, **overrides):
    settings = make_settings(child_target_chars=64, parent_target_chars=192, **overrides)
    return settings, make_dependencies(
        settings, store=store, cache=cache, embedding=embedding, chat=ScriptedChat()
    )


async def test_failed_update_leaves_old_version_serving(store, cache, tenant, kb_id):
    """嵌入失败：旧文档仍 ready、旧答案仍可答、内容代数不动。"""
    settings, deps = _deps(store, cache)
    try:
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        token_before = await store.cache_token(tenant.context, kb_id)
        old_docs = await store.list_documents(tenant.context, kb_id)
        assert len(old_docs) == 1
        old_id = str(old_docs[0]["id"])

        broken = make_dependencies(
            settings, store=store, cache=cache, embedding=FakeEmbedding(16, fail=True)
        )
        try:
            with pytest.raises(UpstreamError, match="旧版本仍在服务"):
                await IngestionPipeline(broken).ingest(tenant.context, kb_id, "a.md", V2.encode())
        finally:
            await broken.models.aclose()

        # 旧版本原样可用：文档还在 ready、内容代数没变、问答照常
        ready = await store.list_documents(tenant.context, kb_id)
        assert [str(item["id"]) for item in ready] == [old_id]
        assert await store.cache_token(tenant.context, kb_id) == token_before
        answer = await QAPipeline(deps).answer(tenant.context, QUESTION, kb_id)
        assert answer.status == "success" and "100" in (answer.answer or "")
    finally:
        await deps.models.aclose()

    # 失败的那次留在 failed，不会混进 ready / pending
    documents = await store.list_documents(tenant.context, kb_id)
    assert len(documents) == 1


async def test_update_keeps_old_document_row_for_historical_evidence(store, cache, tenant, kb_id):
    """旧版本只降级不删行：历史 run 里的 document_id 仍能回取原件。"""
    settings, deps = _deps(store, cache)
    try:
        first = await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        old_sha = str(first["content_sha256"])
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V2.encode())
        broken = make_dependencies(
            settings, store=store, cache=cache, embedding=FakeEmbedding(16, fail=True)
        )
        try:
            with pytest.raises(UpstreamError):
                await IngestionPipeline(broken).ingest(
                    tenant.context, kb_id, "renamed.md", V1.encode()
                )
        finally:
            await broken.models.aclose()
    finally:
        await deps.models.aclose()

    old = await store.get_document(tenant.context, str(first["document_id"]))
    assert old is not None, "旧文档行被删了，历史证据就无法回取"
    assert old["filename"] == "a.md"
    assert str(old["content_sha256"]) == old_sha
    assert await store.get_document_bytes(tenant.context, old_sha) == V1.encode()

    ready = await store.list_documents(tenant.context, kb_id)
    assert len(ready) == 1, "同一文件名只能有一份 ready"
    assert str(ready[0]["id"]) != str(first["document_id"])


async def test_concurrent_same_name_updates_leave_exactly_one_ready_document(
    store, cache, tenant, kb_id
):
    """同名并发更新：advisory lock 串行化，最终只有一份 ready、没有重复块。"""
    settings, deps = _deps(store, cache)
    try:
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        a = IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        b = IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V2.encode())
        results = await asyncio.gather(a, b, return_exceptions=True)
    finally:
        await deps.models.aclose()

    assert all(not isinstance(item, Exception) for item in results), results
    ready = await store.list_documents(tenant.context, kb_id)
    assert len(ready) == 1
    assert await store.cache_token(tenant.context, kb_id)


async def test_model_failure_surfaces_as_upstream_error_not_bad_request():
    """UpstreamError 与 ValueError 是两种语义：前者 503，后者 400。"""
    assert not issubclass(UpstreamError, ValueError)
    assert issubclass(ModelError, RuntimeError)


@pytest.mark.parametrize("filename", ["a.md", "renamed.md"])
async def test_identical_reupload_failure_preserves_ready_document(
    store, cache, tenant, kb_id, filename
):
    settings, deps = _deps(store, cache)
    try:
        first = await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        token = await store.cache_token(tenant.context, kb_id)
        broken = make_dependencies(
            settings, store=store, cache=cache, embedding=FakeEmbedding(16, fail=True)
        )
        try:
            with pytest.raises(UpstreamError):
                await IngestionPipeline(broken).ingest(tenant.context, kb_id, filename, V1.encode())
        finally:
            await broken.models.aclose()
        ready = await store.list_documents(tenant.context, kb_id)
        assert [str(row["id"]) for row in ready] == [first["document_id"]]
        assert ready[0]["filename"] == "a.md"
        assert await store.cache_token(tenant.context, kb_id) == token
        answer = await QAPipeline(deps).answer(tenant.context, QUESTION, kb_id)
        assert answer.status == "success" and "100" in (answer.answer or "")
        assert {item.source.filename for item in answer.evidence} == {"a.md"}
    finally:
        await deps.models.aclose()


@pytest.mark.parametrize("mode", ["incremental", "rebuild"])
async def test_identical_upload_publishes_new_filename(store, cache, tenant, kb_id, mode):
    _, deps = _deps(store, cache)
    overrides = {"embedding_model": "rename-rebuild-test"} if mode == "rebuild" else {}
    _, renamed_deps = _deps(store, cache, **overrides)
    try:
        first = await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        token = await store.cache_token(tenant.context, kb_id)
        renamed = await IngestionPipeline(renamed_deps).ingest(
            tenant.context, kb_id, "renamed.md", V1.encode()
        )

        assert renamed["mode"] == mode
        assert renamed["document_id"] == first["document_id"]
        assert renamed["chunk_count"] == first["chunk_count"]
        assert await store.cache_token(tenant.context, kb_id) != token
        ready = await store.list_documents(tenant.context, kb_id)
        assert [item["filename"] for item in ready] == ["renamed.md"]
        answer = await QAPipeline(renamed_deps).answer(tenant.context, QUESTION, kb_id)
        assert answer.status == "success"
        assert {item.source.filename for item in answer.evidence} == {"renamed.md"}
    finally:
        await renamed_deps.models.aclose()
        await deps.models.aclose()


async def test_rebuild_failure_on_existing_document_marks_upload_failed(
    store, cache, tenant, kb_id
):
    class FailExistingEmbedding(FakeEmbedding):
        async def embed(self, texts):
            if any("100 万元" in value for value in texts):
                raise ModelError("existing document embedding failed")
            return await super().embed(texts)

    _, deps = _deps(store, cache)
    try:
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        token = await store.cache_token(tenant.context, kb_id)
        settings = make_settings(embedding_model="rebuild-test")
        broken = make_dependencies(
            settings, store=store, cache=cache, embedding=FailExistingEmbedding(16)
        )
        try:
            with pytest.raises(UpstreamError, match="旧版本仍在服务"):
                await IngestionPipeline(broken).ingest(tenant.context, kb_id, "b.md", V2.encode())
        finally:
            await broken.models.aclose()
        async with store.tenant_session(tenant.context) as session:
            status = (
                await session.execute(
                    text("SELECT status FROM documents WHERE kb_id = :kb AND filename = 'b.md'"),
                    {"kb": kb_id},
                )
            ).scalar_one()
        assert status == "failed"
        assert await store.cache_token(tenant.context, kb_id) == token
        answer = await QAPipeline(deps).answer(tenant.context, QUESTION, kb_id)
        assert answer.status == "success" and "100" in (answer.answer or "")
    finally:
        await deps.models.aclose()
