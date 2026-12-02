"""单元测试：精排这一段的分支，不连数据库。

精排只在配置了 ``YOUJU_RERANK_URL`` 时才走，CI 里没有 TEI 服务，因此这段逻辑如果
只靠 e2e 覆盖，等于永远不被测——而它恰好决定了「谁进 top_k、门控看哪个分」。
这里直接把 ``QAPipeline._rerank`` 拉出来测，依赖全部替身。
"""

from __future__ import annotations

import pytest

from tests.support import make_models, make_settings
from youju.adapters.models import ModelError
from youju.domain.pipeline import Dependencies, QAPipeline
from youju.ports import Evidence, SourceRef, TenantContext

pytestmark = pytest.mark.unit


def _evidence(citation_id: str, score: float, text: str = "内容") -> Evidence:
    return Evidence(
        citation_id=citation_id,
        chunk_id=citation_id,
        text=text,
        source=SourceRef(document_id="d", filename="f.md"),
        dense_score=score,
        fused_score=score / 100,
    )


class FakeRerank:
    def __init__(self, scores: list[float] | Exception) -> None:
        self.scores = scores
        self.calls: list[list[str]] = []

    async def rerank(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append(list(texts))
        if isinstance(self.scores, Exception):
            raise self.scores
        return self.scores


def _pipeline(rerank: FakeRerank | None, **overrides):
    settings = make_settings(retrieve_top_k=2, rerank_candidates=3, **overrides)
    deps = Dependencies(
        settings=settings,
        store=None,  # type: ignore[arg-type]
        models=make_models(rerank=rerank),
        cache=None,  # type: ignore[arg-type]
        parser=None,  # type: ignore[arg-type]
    )
    return QAPipeline(deps)


async def test_rerank_reorders_and_truncates_to_top_k():
    pipeline = _pipeline(FakeRerank([0.10, 0.90, 0.50]))
    evidence = [_evidence("S1", 0.9), _evidence("S2", 0.5), _evidence("S3", 0.7)]
    result = await pipeline._rerank("问题", evidence)
    assert [item.chunk_id for item in result] == ["S2", "S3"]
    assert result[0].rerank_score == pytest.approx(0.90)
    assert result[0].gate_score == pytest.approx(0.90), "有精排分时门控必须看精排分"
    await pipeline.deps.models.aclose()


async def test_rerank_only_scores_the_configured_pool():
    rerank = FakeRerank([0.9] * 3)
    pipeline = _pipeline(rerank)
    evidence = [_evidence(f"S{i}", 1.0 - i / 10) for i in range(1, 8)]
    await pipeline._rerank("问题", evidence)
    assert len(rerank.calls[0]) == 3, "rerank_candidates 是「只重排前 N 条」的上界"
    await pipeline.deps.models.aclose()


async def test_rerank_failure_falls_back_to_fused_order():
    pipeline = _pipeline(FakeRerank(ModelError("rerank down")))
    evidence = [_evidence("S1", 0.9), _evidence("S2", 0.5), _evidence("S3", 0.7)]
    result = await pipeline._rerank("问题", evidence)
    assert [item.chunk_id for item in result] == ["S1", "S2"]
    assert all(item.rerank_score is None for item in result)
    await pipeline.deps.models.aclose()


async def test_rerank_size_mismatch_falls_back():
    pipeline = _pipeline(FakeRerank([0.9]))
    evidence = [_evidence("S1", 0.9), _evidence("S2", 0.5), _evidence("S3", 0.7)]
    result = await pipeline._rerank("问题", evidence)
    assert [item.chunk_id for item in result] == ["S1", "S2"]
    await pipeline.deps.models.aclose()


async def test_without_reranker_keeps_retrieval_order():
    pipeline = _pipeline(None)
    evidence = [_evidence("S1", 0.2), _evidence("S2", 0.9), _evidence("S3", 0.7)]
    result = await pipeline._rerank("问题", evidence)
    assert [item.chunk_id for item in result] == ["S1", "S2"], "排序权归检索，不能按 dense 重排"
    await pipeline.deps.models.aclose()


async def test_empty_evidence_short_circuits():
    pipeline = _pipeline(FakeRerank([0.9]))
    assert await pipeline._rerank("问题", []) == []
    await pipeline.deps.models.aclose()


async def test_rerank_renumbers_citations_after_reordering():
    pipeline = _pipeline(FakeRerank([0.10, 0.90, 0.50]))
    evidence = [_evidence("S1", 0.9), _evidence("S2", 0.5), _evidence("S3", 0.7)]
    result = await pipeline._rerank("问题", evidence)
    assert [item.chunk_id for item in result] == ["S2", "S3"]
    assert [item.citation_id for item in result] == ["S1", "S2"]
    await pipeline.deps.models.aclose()


async def test_answer_fetches_rerank_candidate_pool_when_reranker_enabled():
    class StubCache:
        async def allow(self, key: str, limit_per_minute: int) -> bool:
            return True

    class StubStore:
        def __init__(self) -> None:
            self.seen_top_k: list[int] = []

        async def cache_token(self, tenant: TenantContext, kb_id: str) -> str:
            return ""

        async def hybrid_search(self, tenant, kb_id, queries, options) -> list[Evidence]:
            self.seen_top_k.append(options.top_k)
            return []

        async def save_run(self, tenant: TenantContext, record) -> str:
            return "run-1"

        async def audit(self, *args) -> None:
            return None

    tenant = TenantContext(tenant_id="t1", key_label="k1")
    for rerank, expected_top_k in [(FakeRerank([]), 30), (None, 8)]:
        store = StubStore()
        settings = make_settings(retrieve_top_k=8, rerank_candidates=30)
        deps = Dependencies(
            settings=settings,
            store=store,  # type: ignore[arg-type]
            models=make_models(rerank=rerank),
            cache=StubCache(),  # type: ignore[arg-type]
            parser=None,  # type: ignore[arg-type]
        )
        try:
            await QAPipeline(deps).answer(tenant, "问题", "kb-1")
        finally:
            await deps.models.aclose()
        assert store.seen_top_k == [expected_top_k]
