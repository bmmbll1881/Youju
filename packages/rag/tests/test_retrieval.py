"""检索层：Dense + BM25 混合召回、RRF 融合、重排、向量缓存、嵌入后端。

覆盖点：融合公式与去重、候选截断、缓存命中不重复解析、嵌入后端切换与降级、
预设（provider/model/维度）与索引一致性。外部服务一律用 stub，测试零网络依赖。"""

import asyncio
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest

from evidence_reflective_rag.bm25 import BM25Index, tokenize
from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container
from evidence_reflective_rag.models import (
    CachedEmbeddingClient,
    DeterministicEmbeddingClient,
    EmbeddingProviderUnavailable,
    OllamaEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
    embedding_client_for_build,
    embedding_client_for_index,
)
from evidence_reflective_rag.rerank import Reranker
from evidence_reflective_rag.retrieval import DenseRetriever
from evidence_reflective_rag.schemas import (
    IndexStatus,
    RetrievalHit,
    RetrievalResult,
    SourceLocation,
)


def test_tokenize_splits_cjk_into_bigrams_and_keeps_ascii_tokens():
    tokens = tokenize("2025年第三季度营业收入为100万元，Q3-2025 12.5%")
    assert "2025" in tokens
    assert "100" in tokens
    assert "12.5%" in tokens
    assert "q3-2025" in tokens
    # CJK 二元组：第三 / 三季 / 季度
    assert {"第三", "三季", "季度"} <= set(tokens)
    # bigram 不应产生 "第" 这样的单字（连续片段长度 >= 2）
    assert "第" not in tokens


def test_tokenize_handles_empty_and_single_cjk_char():
    assert tokenize("") == []
    assert tokenize("额") == ["额"]


def test_bm25_ranks_exact_term_first():
    documents = [
        "本合同约定了违约责任。",
        "营业收入为100万元，净利润为20万元。",
        "提前终止后未约定具体赔偿金额。",
    ]
    index = BM25Index(documents)
    scores = index.scores("营业收入是多少？")
    assert len(scores) == 3
    assert scores[1] == max(scores)
    assert scores[1] > 0
    assert index.ranked_indices("营业收入是多少？")[0] == 1


def test_bm25_returns_zero_scores_when_no_term_overlaps():
    index = BM25Index(["alpha beta", "gamma delta"])
    assert index.scores("zeta") == [0.0, 0.0]
    assert index.ranked_indices("zeta") == []


def test_bm25_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="k1"):
        BM25Index(["doc"], k1=0)
    with pytest.raises(ValueError, match="b must be"):
        BM25Index(["doc"], b=1.5)


def test_bm25_handles_empty_corpus():
    index = BM25Index([])
    assert index.scores("anything") == []
    assert index.ranked_indices("anything") == []


class _StubEmbeddingClient:
    """返回固定向量的查询客户端，用于确定性控制相似度结果"""

    def __init__(self, vector):
        self.vector = vector

    async def embed(self, texts):
        return [list(self.vector) for _ in texts]


def core_retriever(container, vector):
    return DenseRetriever(
        container.repository,
        container.settings,
        embedding_client_factory=lambda settings, config: _StubEmbeddingClient(vector),
    )


def _make_document(container, kb_id, content=b"doc"):
    return container.ingestion.accept_upload(kb_id, "doc.txt", content)


def _make_chunk(document_id, text, embedding, ordinal=0):
    return {
        "document_id": document_id,
        "ordinal": ordinal,
        "text": text,
        "contextual_text": "Document: doc.txt | Section: Untitled",
        "source": {"document_id": document_id, "start": 0, "end": len(text), "section": None},
        "embedding": embedding,
    }


def _build_index(container, kb_id, chunks, dimensions=2):
    version_id = container.repository.create_index_version(
        kb_id, {"embedding_dimensions": dimensions}, [], 0
    )
    container.repository.replace_index_chunks(version_id, chunks)
    container.repository.activate_index_version(version_id, kb_id)
    return version_id


def test_retrieve_ranks_relevant_chunk_first(container):
    kb = container.repository.create_knowledge_base("Ranking")
    document = _make_document(container, kb.id)
    version = _build_index(
        container,
        kb.id,
        [
            _make_chunk(document.id, "alpha", [1.0, 0.0], 0),
            _make_chunk(document.id, "beta", [0.0, 1.0], 1),
        ],
    )
    result = asyncio.run(core_retriever(container, [1.0, 0.0]).retrieve(kb.id, "alpha"))
    assert result.index_version_id == version
    assert [hit.text for hit in result.hits] == ["alpha", "beta"]
    top = result.hits[0]
    assert top.rank == 1
    assert top.dense_score == pytest.approx(1.0)
    assert top.chunk_id
    assert top.source.document_id == document.id
    assert result.hits[1].dense_score == pytest.approx(0.0)


def test_retrieve_returns_empty_hits_without_active_index(container):
    kb = container.repository.create_knowledge_base("Empty")
    result = asyncio.run(core_retriever(container, [1.0, 0.0]).retrieve(kb.id, "anything"))
    assert result.index_version_id is None
    assert result.hits == []


def test_retrieve_rejects_invalid_index_version(container):
    first = container.repository.create_knowledge_base("First")
    second = container.repository.create_knowledge_base("Second")
    retriever = core_retriever(container, [1.0, 0.0])
    with pytest.raises(ValueError, match="not found"):
        asyncio.run(retriever.retrieve(first.id, "q", index_version_id="idx_missing"))
    building = container.repository.create_index_version(
        second.id, {"embedding_dimensions": 2}, [], 0
    )
    with pytest.raises(ValueError, match="does not belong"):
        asyncio.run(retriever.retrieve(first.id, "q", index_version_id=building))
    with pytest.raises(ValueError, match="not queryable"):
        asyncio.run(retriever.retrieve(second.id, "q", index_version_id=building))


def test_retrieve_allows_inactive_index_version(container):
    kb = container.repository.create_knowledge_base("Versions")
    document = _make_document(container, kb.id)
    v1 = _build_index(container, kb.id, [_make_chunk(document.id, "alpha", [1.0, 0.0], 0)])
    _build_index(container, kb.id, [_make_chunk(document.id, "beta", [0.0, 1.0], 0)])
    assert container.repository.get_index_version(v1).status is IndexStatus.INACTIVE
    result = asyncio.run(
        core_retriever(container, [1.0, 0.0]).retrieve(kb.id, "q", index_version_id=v1)
    )
    assert result.index_version_id == v1
    assert [hit.text for hit in result.hits] == ["alpha"]


def test_retrieve_respects_top_k(container):
    kb = container.repository.create_knowledge_base("TopK")
    document = _make_document(container, kb.id)
    _build_index(
        container,
        kb.id,
        [
            _make_chunk(document.id, "alpha", [1.0, 0.0], 0),
            _make_chunk(document.id, "beta", [0.8, 0.2], 1),
            _make_chunk(document.id, "gamma", [0.0, 1.0], 2),
        ],
    )
    result = asyncio.run(core_retriever(container, [1.0, 0.0]).retrieve(kb.id, "q", top_k=2))
    assert [hit.rank for hit in result.hits] == [1, 2]
    assert [hit.text for hit in result.hits] == ["alpha", "beta"]


def test_fuse_query_results_deduplicates_and_reranks_hits(container):
    retriever = core_retriever(container, [1.0, 0.0])

    def hit(chunk_id, text, score, rank):
        return RetrievalHit(
            chunk_id=chunk_id,
            text=text,
            contextual_text=text,
            source={"document_id": "doc", "start": 0, "end": len(text), "section": None},
            dense_score=score,
            rank=rank,
        )

    first = RetrievalResult(
        index_version_id="idx",
        query="first",
        hits=[
            hit("b", "b", 0.8, 1),
            hit("a", "a", 0.7, 2),
        ],
    )
    second = RetrievalResult(
        index_version_id="idx",
        query="second",
        hits=[
            hit("a", "a", 0.9, 1),
            hit("c", "c", 0.6, 2),
        ],
    )
    fused = retriever.fuse_query_results([first, second], top_k=2)
    assert [hit.chunk_id for hit in fused.hits] == ["a", "b"]
    assert [hit.rank for hit in fused.hits] == [1, 2]
    assert fused.hits[0].dense_score == pytest.approx(0.9)


def test_retrieve_endpoint_contract(client, container):
    kb = container.repository.create_knowledge_base("API")
    content = "2025 年第三季度营收为 100 万元。"
    container.ingestion.accept_upload(kb.id, "report.txt", content.encode("utf-8"))
    client.post(f"/v1/knowledge-bases/{kb.id}/index-builds")
    # query 与 chunk.text 完全一致：确定性 embedding 同文本同向量，相似度恒为 1.0
    response = client.post("/v1/retrieve", json={"knowledge_base_id": kb.id, "query": content})
    assert response.status_code == 200
    body = response.json()
    assert body["hits"][0]["rank"] == 1
    assert body["hits"][0]["dense_score"] == pytest.approx(1.0)
    assert body["index_version_id"] == container.repository.resolve_active_index(kb.id)


def test_retrieve_endpoint_validates_requests(client, container):
    missing = client.post("/v1/retrieve", json={"knowledge_base_id": "kb_x", "query": "q"})
    assert missing.status_code == 404
    kb = container.repository.create_knowledge_base("Validation")
    invalid = client.post(
        "/v1/retrieve",
        json={"knowledge_base_id": kb.id, "query": "q", "index_version_id": "idx_missing"},
    )
    assert invalid.status_code == 400


# ---------------------------------------------------------- 混合检索（Dense + BM25 + RRF）


def _hybrid_corpus(container):
    """构造语义与关键词分歧的语料：
    - alpha 语义最相似（dense 1.0），但不含查询词
    - zeta 语义略低（dense ~0.994），但精确包含查询词
    """
    kb = container.repository.create_knowledge_base("Hybrid")
    document = _make_document(container, kb.id)
    _build_index(
        container,
        kb.id,
        [
            _make_chunk(document.id, "alpha", [1.0, 0.0], 0),
            _make_chunk(document.id, "zeta", [0.9, 0.1], 1),
        ],
    )
    return kb


def _retriever_with(container, vector, hybrid: bool):
    settings = container.settings.model_copy(update={"enable_hybrid_search": hybrid})
    return DenseRetriever(
        container.repository,
        settings,
        embedding_client_factory=lambda settings, config: _StubEmbeddingClient(vector),
    )


def test_hybrid_promotes_keyword_exact_chunk_but_keeps_true_dense_score(container):
    kb = _hybrid_corpus(container)
    result = asyncio.run(_retriever_with(container, [1.0, 0.0], True).retrieve(kb.id, "zeta"))

    assert result.hits[0].text == "zeta"  # BM25 命中把它顶到第一
    top = result.hits[0]
    # dense_score 必须仍是真实余弦值，不能写成 RRF 分数（否则证据门控阈值失效）
    assert top.dense_score == pytest.approx(0.9 / (0.9**2 + 0.1**2) ** 0.5, rel=1e-6)
    assert top.bm25_score > 0
    assert top.fused_score > result.hits[1].fused_score


def test_hybrid_disabled_keeps_pure_dense_order(container):
    kb = _hybrid_corpus(container)
    result = asyncio.run(_retriever_with(container, [1.0, 0.0], False).retrieve(kb.id, "zeta"))

    assert [hit.text for hit in result.hits] == ["alpha", "zeta"]
    assert result.hits[0].dense_score == pytest.approx(1.0)
    assert all(hit.bm25_score == 0.0 and hit.fused_score == 0.0 for hit in result.hits)


def test_hybrid_falls_back_to_dense_when_no_keyword_overlap(container):
    kb = _hybrid_corpus(container)
    result = asyncio.run(_retriever_with(container, [1.0, 0.0], True).retrieve(kb.id, "zzz"))

    assert [hit.text for hit in result.hits] == ["alpha", "zeta"]
    assert all(hit.bm25_score == 0.0 for hit in result.hits)


def test_rrf_rewards_chunks_hit_by_both_paths(container):
    kb = container.repository.create_knowledge_base("Consensus")
    document = _make_document(container, kb.id)
    _build_index(
        container,
        kb.id,
        [
            _make_chunk(document.id, "alpha", [1.0, 0.0], 0),
            _make_chunk(document.id, "keyword beta", [0.6, 0.4], 1),
            _make_chunk(document.id, "keyword", [0.1, 0.9], 2),
        ],
    )
    result = asyncio.run(
        _retriever_with(container, [1.0, 0.0], True).retrieve(kb.id, "keyword", top_k=3)
    )

    fused = {hit.text: hit.fused_score for hit in result.hits}
    # "keyword beta" 同时被 dense（rank 2）与 bm25（rank 2）命中；"keyword" 只在 bm25（rank 1）
    assert fused["keyword beta"] > 0
    assert fused["keyword"] > 0
    assert fused["keyword beta"] + fused["keyword"] > fused["alpha"]


def rerank_hit(
    chunk_id: str, text: str, rank: int, dense: float, bm25: float = 0.0
) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        text=text,
        contextual_text="doc",
        source=SourceLocation(document_id="doc_1", start=0, end=len(text), section=None),
        dense_score=dense,
        rank=rank,
        bm25_score=bm25,
    )


def rerank_result(*hits: RetrievalHit) -> RetrievalResult:
    return RetrievalResult(index_version_id="idx_1", hits=list(hits), query="q")


def test_rerank_promotes_chunk_that_actually_covers_the_question():
    """dense 稍低但真正包含问题词的片段应排到第一。"""
    result = rerank_result(
        rerank_hit("c1", "无关的段落，讨论天气与交通。", 1, dense=0.92),
        rerank_hit("c2", "合同未约定提前终止后的具体赔偿金额。", 2, dense=0.80),
    )
    reranked = Reranker().rerank("合同约定的赔偿金额是多少？", result)

    assert [hit.chunk_id for hit in reranked.hits] == ["c2", "c1"]
    assert [hit.rank for hit in reranked.hits] == [1, 2]
    assert reranked.hits[0].rerank_score > reranked.hits[1].rerank_score


def test_rerank_demotes_chunk_with_mismatched_temporal_constraint():
    result = rerank_result(
        rerank_hit("c1", "2026年第一季度营业收入为200万元。", 1, dense=0.90),
        rerank_hit("c2", "2025年第三季度营业收入为100万元。", 2, dense=0.88),
    )
    reranked = Reranker().rerank("2025年第三季度营业收入是多少？", result)

    assert [hit.chunk_id for hit in reranked.hits] == ["c2", "c1"]


def test_rerank_keeps_tail_beyond_top_n_untouched():
    hits = [rerank_hit(f"c{index}", f"片段 {index}", index, dense=0.5) for index in range(1, 5)]
    reranked = Reranker(top_n=2).rerank("片段", rerank_result(*hits))

    assert [hit.chunk_id for hit in reranked.hits] == ["c1", "c2", "c3", "c4"]
    assert reranked.hits[2].rerank_score == 0.0
    assert reranked.hits[3].rank == 4


def test_rerank_is_deterministic_for_equal_scores():
    result = rerank_result(
        rerank_hit("c1", "同样内容。", 1, dense=0.5),
        rerank_hit("c2", "同样内容。", 2, dense=0.5),
    )
    reranked = Reranker().rerank("其他问题", result)
    assert [hit.chunk_id for hit in reranked.hits] == ["c1", "c2"]


def test_rerank_leaves_dense_score_untouched():
    result = rerank_result(rerank_hit("c1", "合同约定违约责任。", 1, dense=0.73))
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
        hits=[rerank_hit("c1", "合同有效期自2025年1月1日起。", 1, dense=0.14)],
        query="合同有效期",
        degraded_embedding=True,
        embedding_backend="deterministic",
    )
    reranked = Reranker().rerank("合同有效期", result)

    assert reranked.degraded_embedding is True
    assert reranked.embedding_backend == "deterministic"
    assert reranked.index_version_id == "idx_1"
    assert reranked.query == "合同有效期"


class _StubEmbeddingClient:
    def __init__(self, vector):
        self.vector = vector

    async def embed(self, texts):
        return [list(self.vector) for _ in texts]


def _build_corpus(container, kb_name, count=3, dim=4):
    kb = container.repository.create_knowledge_base(kb_name)
    document = container.ingestion.accept_upload(kb.id, "doc.txt", b"doc")
    version_id = container.repository.create_index_version(
        kb.id, {"embedding_dimensions": dim}, [], count
    )
    chunks = []
    for index in range(count):
        text = f"片段{index}"
        embedding = [0.0] * dim
        embedding[index % dim] = 1.0
        chunks.append(
            {
                "document_id": document.id,
                "ordinal": index,
                "text": text,
                "contextual_text": "Document: doc.txt | Section: Untitled",
                "source": {
                    "document_id": document.id,
                    "start": 0,
                    "end": len(text),
                    "section": None,
                },
                "embedding": embedding,
            }
        )
    container.repository.replace_index_chunks(version_id, chunks)
    container.repository.activate_index_version(version_id, kb.id)
    return kb


def cache_retriever(container, vector, **overrides):
    settings = container.settings.model_copy(update=overrides) if overrides else container.settings
    return DenseRetriever(
        container.repository,
        settings,
        embedding_client_factory=lambda settings, config: _StubEmbeddingClient(vector),
    )


def _count_loads(retriever, monkeypatch):
    counter = {"calls": 0}
    original = retriever.repository.load_dense_chunks

    def counting(index_id):
        counter["calls"] += 1
        return original(index_id)

    monkeypatch.setattr(retriever.repository, "load_dense_chunks", counting)
    return counter


def test_second_query_reuses_cached_matrix(container, monkeypatch):
    kb = _build_corpus(container, "CacheHit")
    retriever = cache_retriever(container, [1.0, 0.0, 0.0, 0.0])
    counter = _count_loads(retriever, monkeypatch)

    first = asyncio.run(retriever.retrieve(kb.id, "片段0"))
    second = asyncio.run(retriever.retrieve(kb.id, "片段1"))

    assert counter["calls"] == 1, "第二次查询不应再读表"
    assert [hit.rank for hit in first.hits] == [hit.rank for hit in second.hits]


def test_cache_can_be_disabled(container, monkeypatch):
    kb = _build_corpus(container, "CacheOff")
    retriever = cache_retriever(container, [1.0, 0.0, 0.0, 0.0], enable_vector_cache=False)
    counter = _count_loads(retriever, monkeypatch)

    asyncio.run(retriever.retrieve(kb.id, "片段0"))
    asyncio.run(retriever.retrieve(kb.id, "片段0"))

    assert counter["calls"] == 2


def test_oversized_corpus_is_not_cached(container, monkeypatch):
    kb = _build_corpus(container, "TooBig", count=4)
    retriever = cache_retriever(container, [1.0, 0.0, 0.0, 0.0], vector_cache_max_chunks=2)
    counter = _count_loads(retriever, monkeypatch)

    asyncio.run(retriever.retrieve(kb.id, "片段0"))
    asyncio.run(retriever.retrieve(kb.id, "片段0"))

    assert counter["calls"] == 2


def test_cached_and_uncached_paths_return_the_same_scores(container):
    kb = _build_corpus(container, "Parity")
    vector = [0.6, 0.8, 0.0, 0.0]

    cached = asyncio.run(cache_retriever(container, vector).retrieve(kb.id, "片段0"))
    uncached = asyncio.run(
        cache_retriever(container, vector, enable_vector_cache=False).retrieve(kb.id, "片段0")
    )

    assert [hit.text for hit in cached.hits] == [hit.text for hit in uncached.hits]
    for left, right in zip(cached.hits, uncached.hits, strict=True):
        assert left.dense_score == pytest.approx(right.dense_score, rel=1e-6)


def test_invalidate_cache_forces_reload(container, monkeypatch):
    kb = _build_corpus(container, "Invalidate")
    retriever = cache_retriever(container, [1.0, 0.0, 0.0, 0.0])
    counter = _count_loads(retriever, monkeypatch)

    asyncio.run(retriever.retrieve(kb.id, "片段0"))
    retriever.invalidate_cache()
    asyncio.run(retriever.retrieve(kb.id, "片段0"))

    assert counter["calls"] == 2


def test_cache_is_keyed_per_index_version(container, monkeypatch):
    """同一知识库重建索引后是新的 index_version，必须各建一份快照。"""
    kb = _build_corpus(container, "Versions", count=2)
    retriever = cache_retriever(container, [1.0, 0.0, 0.0, 0.0])
    counter = _count_loads(retriever, monkeypatch)

    first_version = container.repository.resolve_active_index(kb.id)
    asyncio.run(retriever.retrieve(kb.id, "片段0"))
    assert counter["calls"] == 1

    second_version = container.repository.create_index_version(
        kb.id, {"embedding_dimensions": 4}, [], 2
    )
    document_id = container.repository.get_ready_documents(kb.id)[0].id
    container.repository.replace_index_chunks(
        second_version,
        [
            {
                "document_id": document_id,
                "ordinal": index,
                "text": f"新片段{index}",
                "contextual_text": "doc",
                "source": {
                    "document_id": document_id,
                    "start": 0,
                    "end": 4,
                    "section": None,
                },
                "embedding": [1.0, 0.0, 0.0, 0.0],
            }
            for index in range(2)
        ],
    )
    container.repository.activate_index_version(second_version, kb.id)

    asyncio.run(retriever.retrieve(kb.id, "新片段0"))
    asyncio.run(retriever.retrieve(kb.id, "新片段1"))

    assert first_version != second_version
    # 每个版本各读一次表，后续查询命中各自快照
    assert counter["calls"] == 2


def test_hits_still_carry_expected_fields(container):
    kb = _build_corpus(container, "Fields")
    result = asyncio.run(cache_retriever(container, [1.0, 0.0, 0.0, 0.0]).retrieve(kb.id, "片段0"))
    assert isinstance(result.hits[0], RetrievalHit)
    assert 0.0 <= result.hits[0].dense_score <= 1.0


SEMANTIC_DIM = 16


def _stub_vector(text: str) -> list[float]:
    """按字符累加到固定维度后归一化：相同/相近文本得到相近向量。"""
    vector = [0.0] * SEMANTIC_DIM
    for index, char in enumerate(text):
        vector[(ord(char) + index) % SEMANTIC_DIM] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class _StubEmbeddings(BaseHTTPRequestHandler):
    requests: ClassVar[list[dict]] = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        type(self).requests.append(payload)
        inputs = payload["input"]
        if not isinstance(inputs, list):
            inputs = [inputs]
        body = {
            "data": [
                {"index": index, "embedding": _stub_vector(text)}
                for index, text in enumerate(inputs)
            ],
            "model": payload.get("model", "stub"),
        }
        raw = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):  # 静音
        return


@pytest.fixture
def stub_server():
    _StubEmbeddings.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubEmbeddings)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def _settings(tmp_path, base_url, **overrides):
    return Settings(
        data_dir=tmp_path / "data",
        embedding_provider="openai-compatible",
        embedding_api_key="test-key",
        embedding_base_url=base_url,
        embedding_model="stub-embed-1",
        embedding_dimensions=SEMANTIC_DIM,
        embedding_batch_size=2,
        enable_reflection=False,
        **overrides,
    )


def test_openai_client_sends_batches_and_returns_vectors(stub_server):
    client = OpenAICompatibleEmbeddingClient(
        dim=SEMANTIC_DIM, api_key="k", model="stub-embed-1", base_url=stub_server, batch_size=2
    )
    vectors = asyncio.run(client.embed(["甲", "乙", "丙"]))

    assert len(vectors) == 3
    assert all(len(vector) == SEMANTIC_DIM for vector in vectors)
    # 3 条文本 + batch_size=2 -> 两批
    assert [len(request["input"]) for request in _StubEmbeddings.requests] == [2, 1]
    # 默认不带 dimensions（避免兼容网关报错）
    assert all("dimensions" not in request for request in _StubEmbeddings.requests)


def test_openai_client_reports_dimension_mismatch_with_actionable_message(stub_server):
    client = OpenAICompatibleEmbeddingClient(
        dim=8, api_key="k", model="stub-embed-1", base_url=stub_server
    )
    with pytest.raises(ValueError, match="RAG_EMBEDDING_DIMENSIONS"):
        asyncio.run(client.embed(["甲"]))


def test_ingest_and_retrieve_use_semantic_embedding_and_record_provenance(tmp_path, stub_server):
    container = Container(_settings(tmp_path, stub_server))
    container.initialize()
    kb = container.repository.create_knowledge_base("Semantic")

    content = (
        "# 财务概览\n\n2025年第三季度营业收入为100万元。\n\n"
        "# 合同条款\n\n合同未约定自动续约期限。\n"
    ).encode()
    container.ingestion.accept_upload(kb.id, "doc.md", content)
    version_id = asyncio.run(container.ingestion.build_index(kb.id, activate=True))

    version = container.repository.get_index_version(version_id)
    assert version.config["embedding_backend"] == "openai-compatible"
    assert version.config["embedding_model"] == "stub-embed-1"
    assert version.config["embedding_dimensions"] == SEMANTIC_DIM
    assert version.config["embedding_base_url"] == stub_server

    result = asyncio.run(container.retriever.retrieve(kb.id, "2025年第三季度营业收入是多少？"))
    assert result.hits
    assert "营业收入" in result.hits[0].text


def test_embedding_cache_avoids_duplicate_requests(stub_server):
    inner = OpenAICompatibleEmbeddingClient(
        dim=SEMANTIC_DIM, api_key="k", model="stub-embed-1", base_url=stub_server
    )
    client = CachedEmbeddingClient(inner, max_entries=8)

    first = asyncio.run(client.embed(["同样的文本", "另一段"]))
    second = asyncio.run(client.embed(["同样的文本", "另一段"]))

    assert first == second
    assert client.hits == 2 and client.misses == 2
    assert len(_StubEmbeddings.requests) == 1  # 第二次全部命中缓存，不再请求


def test_query_time_client_never_falls_back_to_deterministic(monkeypatch):
    """查询期必须用与索引一致的向量空间：远端失败要报错，而不是悄悄换成本地向量。"""
    client = OpenAICompatibleEmbeddingClient(
        dim=SEMANTIC_DIM,
        api_key="k",
        model="stub-embed-1",
        base_url="http://127.0.0.1:1/v1",
        allow_fallback=False,
        timeout_seconds=0.2,
    )

    def boom(_texts):
        raise OSError("provider down")

    monkeypatch.setattr(client, "_embed_remote", boom)
    with pytest.raises(EmbeddingProviderUnavailable):
        asyncio.run(client.embed(["任意文本"]))


def test_deterministic_client_still_available_as_explicit_choice():
    client = DeterministicEmbeddingClient(8)
    vectors = asyncio.run(client.embed(["离线可复现"]))
    assert len(vectors[0]) == 8


def _unwrap(client):
    """构建期的 OpenAI 客户端会被套一层缓存，这里取出真实实现。"""
    return client.client if isinstance(client, CachedEmbeddingClient) else client


def test_code_default_is_offline_deterministic(monkeypatch):
    for key in ("RAG_EMBEDDING_PROVIDER", "RAG_EMBEDDING_MODEL", "RAG_EMBEDDING_DIMENSIONS"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings(_env_file=None)
    assert settings.embedding_provider == "deterministic"
    assert settings.embedding_dimensions == 384


def test_deterministic_preset():
    settings = Settings(embedding_provider="deterministic", embedding_dimensions=384)
    client = embedding_client_for_build(settings)
    assert isinstance(client, DeterministicEmbeddingClient)
    assert client.dim == 384


@pytest.mark.parametrize(
    ("model", "dim"),
    [("qwen3-embedding:0.6b", 1024), ("qwen3-embedding:4b", 2560)],
)
def test_ollama_presets_keep_model_and_dimension(model, dim):
    settings = Settings(
        embedding_provider="ollama",
        embedding_model=model,
        embedding_base_url="http://127.0.0.1:11434",
        embedding_dimensions=dim,
    )
    client = embedding_client_for_build(settings)
    assert isinstance(client, OllamaEmbeddingClient)
    assert client.model == model
    assert client.dim == dim
    # 本地模型首次加载很慢，超时必须留余量（>60s）
    assert client.timeout_seconds >= 60


def test_openai_compatible_preset_is_wrapped_in_cache(monkeypatch):
    monkeypatch.setenv("RAG_ENABLE_EMBEDDING_CACHE", "true")
    settings = Settings(
        embedding_provider="openai-compatible",
        embedding_model="text-embedding-3-small",
        embedding_base_url="https://api.openai.com/v1",
        embedding_api_key="test-key",
        embedding_dimensions=1536,
    )
    client = embedding_client_for_build(settings)
    assert isinstance(client, CachedEmbeddingClient)
    inner = _unwrap(client)
    assert isinstance(inner, OpenAICompatibleEmbeddingClient)
    assert inner.dim == 1536
    # 默认不带 dimensions 参数，兼容会拒绝该参数的网关
    assert inner.send_dimensions is False


def test_index_client_rebuilds_the_same_vector_space():
    """查询期必须依据索引记录的 provenance 重建客户端，而不是用当前 .env 的配置。"""
    settings = Settings(
        embedding_provider="deterministic",
        embedding_api_key="unused",
    )
    index_config = {
        "embedding_backend": "openai-compatible",
        "embedding_model": "bge-large-zh",
        "embedding_base_url": "https://provider.example/v1",
        "embedding_dimensions": 1024,
    }
    client = _unwrap(embedding_client_for_index(settings, index_config))
    assert isinstance(client, OpenAICompatibleEmbeddingClient)
    assert client.model == "bge-large-zh"
    assert client.dim == 1024
    # 查询期禁止降级，避免静默换到另一个向量空间
    assert client.allow_fallback is False


def test_ollama_index_client_uses_recorded_model():
    settings = Settings()
    client = embedding_client_for_index(
        settings,
        {
            "embedding_backend": "ollama",
            "embedding_model": "qwen3-embedding:4b",
            "embedding_base_url": "http://127.0.0.1:11434",
            "embedding_dimensions": 2560,
        },
    )
    assert isinstance(client, OllamaEmbeddingClient)
    assert client.model == "qwen3-embedding:4b"
    assert client.dim == 2560


def test_unknown_index_backend_is_rejected():
    """无法识别的 backend 必须报错，而不是退化成某个默认向量空间。"""
    with pytest.raises(ValueError, match="provenance"):
        embedding_client_for_index(
            Settings(), {"embedding_backend": "faiss", "embedding_dimensions": 8}
        )


DEGRADED_DIM = 16


class _FailingClient:
    """模拟 Ollama/云端不可用。"""

    async def embed(self, texts):
        raise EmbeddingProviderUnavailable("provider is down")


def _corpus(container, name="Degraded"):
    kb = container.repository.create_knowledge_base(name)
    document = container.ingestion.accept_upload(kb.id, "doc.txt", b"doc")
    version_id = container.repository.create_index_version(
        kb.id,
        {
            "embedding_dimensions": DEGRADED_DIM,
            "embedding_backend": "deterministic",
            "embedding_algorithm": DeterministicEmbeddingClient.ALGORITHM,
        },
        [],
        2,
    )
    # 片段向量用确定性客户端算，这样"正常路径"与"降级路径"应给出完全一致的排序
    vectors = DeterministicEmbeddingClient(DEGRADED_DIM).embed_sync(["alpha", "beta"])
    chunks = []
    for index, (text, embedding) in enumerate(zip(["alpha", "beta"], vectors, strict=True)):
        chunks.append(
            {
                "document_id": document.id,
                "ordinal": index,
                "text": text,
                "contextual_text": "Document: doc.txt | Section: Untitled",
                "source": {
                    "document_id": document.id,
                    "start": 0,
                    "end": len(text),
                    "section": None,
                },
                "embedding": embedding,
            }
        )
    container.repository.replace_index_chunks(version_id, chunks)
    container.repository.activate_index_version(version_id, kb.id)
    return kb


def degraded_retriever(container, **overrides):
    settings = container.settings.model_copy(update=overrides) if overrides else container.settings
    return DenseRetriever(
        container.repository,
        settings,
        embedding_client_factory=lambda settings, config: _FailingClient(),
    )


def test_falls_back_to_deterministic_vectors(container):
    kb = _corpus(container)
    result = asyncio.run(degraded_retriever(container).retrieve(kb.id, "alpha"))

    assert result.degraded_embedding is True
    assert result.hits, "降级后仍应返回命中，而不是空结果"
    assert result.hits[0].text == "alpha"


def test_degraded_hits_are_ranked_consistently(container):
    """降级路径与正常确定性路径应给出同样的排序（同一向量空间、同一逻辑）。"""
    kb = _corpus(container, "Parity")
    degraded = asyncio.run(degraded_retriever(container).retrieve(kb.id, "beta"))

    normal_retriever = DenseRetriever(container.repository, container.settings)
    normal = asyncio.run(normal_retriever.retrieve(kb.id, "beta"))

    assert normal.degraded_embedding is False
    assert [hit.text for hit in degraded.hits] == [hit.text for hit in normal.hits]
    for left, right in zip(degraded.hits, normal.hits, strict=True):
        assert left.dense_score == pytest.approx(right.dense_score, rel=1e-6)


def test_fallback_can_be_disabled(container):
    kb = _corpus(container, "Strict")
    retriever = degraded_retriever(container, embedding_fallback="error")

    with pytest.raises(EmbeddingProviderUnavailable):
        asyncio.run(retriever.retrieve(kb.id, "alpha"))


def test_degraded_matrix_is_cached_per_index_version(container, monkeypatch):
    kb = _corpus(container, "Cached")
    retriever = degraded_retriever(container)
    counter = {"calls": 0}
    original = retriever.repository.load_dense_chunks

    def counting(index_id):
        counter["calls"] += 1
        return original(index_id)

    monkeypatch.setattr(retriever.repository, "load_dense_chunks", counting)

    asyncio.run(retriever.retrieve(kb.id, "alpha"))
    asyncio.run(retriever.retrieve(kb.id, "beta"))

    assert counter["calls"] == 1
