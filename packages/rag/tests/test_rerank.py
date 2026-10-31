import pytest

from evidence_reflective_rag.rerank import Reranker
from evidence_reflective_rag.schemas import RetrievalHit, RetrievalResult, SourceLocation


def _hit(chunk_id: str, text: str, rank: int, dense: float, bm25: float = 0.0) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        text=text,
        contextual_text="doc",
        source=SourceLocation(document_id="doc_1", start=0, end=len(text), section=None),
        dense_score=dense,
        rank=rank,
        bm25_score=bm25,
    )


def _result(*hits: RetrievalHit) -> RetrievalResult:
    return RetrievalResult(index_version_id="idx_1", hits=list(hits), query="q")


def test_rerank_promotes_chunk_that_actually_covers_the_question():
    """dense 稍低但真正包含问题词的片段应排到第一。"""
    result = _result(
        _hit("c1", "无关的段落，讨论天气与交通。", 1, dense=0.92),
        _hit("c2", "合同未约定提前终止后的具体赔偿金额。", 2, dense=0.80),
    )
    reranked = Reranker().rerank("合同约定的赔偿金额是多少？", result)

    assert [hit.chunk_id for hit in reranked.hits] == ["c2", "c1"]
    assert [hit.rank for hit in reranked.hits] == [1, 2]
    assert reranked.hits[0].rerank_score > reranked.hits[1].rerank_score


def test_rerank_demotes_chunk_with_mismatched_temporal_constraint():
    result = _result(
        _hit("c1", "2026年第一季度营业收入为200万元。", 1, dense=0.90),
        _hit("c2", "2025年第三季度营业收入为100万元。", 2, dense=0.88),
    )
    reranked = Reranker().rerank("2025年第三季度营业收入是多少？", result)

    assert [hit.chunk_id for hit in reranked.hits] == ["c2", "c1"]


def test_rerank_keeps_tail_beyond_top_n_untouched():
    hits = [_hit(f"c{index}", f"片段 {index}", index, dense=0.5) for index in range(1, 5)]
    reranked = Reranker(top_n=2).rerank("片段", _result(*hits))

    assert [hit.chunk_id for hit in reranked.hits] == ["c1", "c2", "c3", "c4"]
    assert reranked.hits[2].rerank_score == 0.0
    assert reranked.hits[3].rank == 4


def test_rerank_is_deterministic_for_equal_scores():
    result = _result(
        _hit("c1", "同样内容。", 1, dense=0.5),
        _hit("c2", "同样内容。", 2, dense=0.5),
    )
    reranked = Reranker().rerank("其他问题", result)
    assert [hit.chunk_id for hit in reranked.hits] == ["c1", "c2"]


def test_rerank_leaves_dense_score_untouched():
    result = _result(_hit("c1", "合同约定违约责任。", 1, dense=0.73))
    reranked = Reranker().rerank("违约责任", result)
    assert reranked.hits[0].dense_score == pytest.approx(0.73)


def test_rerank_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="top_n"):
        Reranker(top_n=0)
    with pytest.raises(ValueError, match="weights"):
        Reranker(weights=(0.0, 0.0, 0.0, 0.0))


def test_rerank_preserves_retrieval_metadata():
    """重排只能换顺序，不能把降级标记/向量空间丢掉。

    早期版本重建了 RetrievalResult，``degraded_embedding`` 与 ``embedding_backend``
    静默变成默认值，门控于是按语义阈值去卡确定性分数，正确证据被误判为不足。
    """
    result = RetrievalResult(
        index_version_id="idx_1",
        hits=[_hit("c1", "合同有效期自2025年1月1日起。", 1, dense=0.14)],
        query="合同有效期",
        degraded_embedding=True,
        embedding_backend="deterministic",
    )
    reranked = Reranker().rerank("合同有效期", result)

    assert reranked.degraded_embedding is True
    assert reranked.embedding_backend == "deterministic"
    assert reranked.index_version_id == "idx_1"
    assert reranked.query == "合同有效期"
