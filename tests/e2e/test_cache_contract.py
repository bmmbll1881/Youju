"""E2E：缓存契约——命中要带证据、要属于本次请求、文档更新后必须失效。

这三条以前都是窟窿：命中返回 ``evidence=()``（等于「有答案没证据」）、
``run_id`` 指向上一次请求（回放到别人的记录）、以及增量导入不换索引版本导致
旧答案继续命中（回查到一份已经不存在的事实）。
"""

from __future__ import annotations

import pytest

from tests.support import ScriptedChat, make_dependencies, make_settings
from youju.domain.pipeline import IngestionPipeline, QAPipeline

pytestmark = pytest.mark.e2e

QUESTION = "2025 年第三季度营业收入是多少？"

V1 = """# 经营数据

## 营业收入

2025 年第三季度营业收入为 100 万元。
2025 年第二季度营业收入为 90 万元。
"""

V2 = V1.replace("100 万元", "777 万元")


def _deps(store, cache, **overrides):
    settings = make_settings(child_target_chars=64, parent_target_chars=192, **overrides)
    return settings, make_dependencies(settings, store=store, cache=cache, chat=ScriptedChat())


async def test_cache_hit_returns_evidence_and_belongs_to_this_request(store, cache, tenant, kb_id):
    settings, deps = _deps(store, cache)
    try:
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        pipeline = QAPipeline(deps)
        first = await pipeline.answer(tenant.context, QUESTION, kb_id, trace_id="trace-1")
        second = await pipeline.answer(tenant.context, QUESTION, kb_id, trace_id="trace-2")
    finally:
        await deps.models.aclose()

    assert first.status == "success"
    assert second.usage.get("cache") == "hit"
    # 命中不是「只剩一句话」：证据、引用、页码都要在
    assert second.evidence, "缓存命中必须带回完整证据"
    assert len(second.evidence) == len(first.evidence)
    assert second.evidence[0].source.document_id
    assert second.citations == first.citations
    assert "100" in (second.answer or "")
    # 本次请求要有自己的 run：trace 与 run_id 都不能是上一次的
    assert second.trace_id == "trace-2"
    assert second.run_id != first.run_id
    record = await store.get_run(tenant.context, second.run_id)
    assert record is not None
    assert str(record["trace_id"]) == "trace-2"
    assert (record["usage_json"] or {}).get("cache") == "hit"


async def test_document_update_invalidates_cached_answer(store, cache, tenant, kb_id):
    settings, deps = _deps(store, cache)
    try:
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        pipeline = QAPipeline(deps)
        before_token = await store.cache_token(tenant.context, kb_id)
        first = await pipeline.answer(tenant.context, QUESTION, kb_id)
        cached = await pipeline.answer(tenant.context, QUESTION, kb_id)
        assert cached.usage.get("cache") == "hit"

        # 同名文档、内容更新：既是「文档更新」，也是对缓存失效的检验
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V2.encode())
        after_token = await store.cache_token(tenant.context, kb_id)
        refreshed = await pipeline.answer(tenant.context, QUESTION, kb_id)
    finally:
        await deps.models.aclose()

    assert after_token != before_token, "写入必须推进内容代数"
    assert refreshed.usage.get("cache") != "hit", "文档更新后不能继续命中旧答案"
    assert "777" in (refreshed.answer or "")
    assert "100" not in (refreshed.answer or "")
    assert "100" in (first.answer or "")

    # 旧文档不能还留在库里参与检索（同名即同一份文档）
    documents = await store.list_documents(tenant.context, kb_id)
    assert len(documents) == 1


async def test_model_identity_mismatch_abstains_instead_of_mixing_vectors(
    store, cache, tenant, kb_id
):
    """维度相同、模型不同：必须拒答，而不是拿两个空间的向量硬算余弦。"""
    settings, deps = _deps(store, cache, embedding_model="model-a")
    try:
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        switched = make_dependencies(
            make_settings(embedding_model="model-b", child_target_chars=64),
            store=store,
            cache=cache,
            chat=ScriptedChat(),
        )
        try:
            result = await QAPipeline(switched).answer(tenant.context, QUESTION, kb_id)
        finally:
            await switched.models.aclose()
    finally:
        await deps.models.aclose()

    assert result.status == "abstain"
    assert result.failure_type == "model_mismatch"
    assert result.answer is None
    assert "model-b" in (result.reason or "")


async def test_cache_key_covers_chat_model_and_verifier_threshold(store, cache, tenant, kb_id):
    """缓存指纹要覆盖「会影响答案或判定」的全部配置，否则调了阈值还在返回旧答案。"""
    settings, deps = _deps(store, cache)
    try:
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
        first = await QAPipeline(deps).answer(tenant.context, QUESTION, kb_id)
        cached = await QAPipeline(deps).answer(tenant.context, QUESTION, kb_id)
        assert cached.usage.get("cache") == "hit"

        variants = {
            "换 chat 模型": dict(chat_model="another-chat"),
            "提高校验阈值": dict(verifier_coverage_threshold=0.95),
            "开关查询改写": dict(query_rewrite=True),
        }
        for label, overrides in variants.items():
            switched = make_dependencies(
                make_settings(child_target_chars=64, parent_target_chars=192, **overrides),
                store=store,
                cache=cache,
                chat=ScriptedChat(),
            )
            try:
                result = await QAPipeline(switched).answer(tenant.context, QUESTION, kb_id)
            finally:
                await switched.models.aclose()
            assert result.usage.get("cache") != "hit", f"{label} 之后不该命中旧缓存"
    finally:
        await deps.models.aclose()
    assert first.status == "success"
