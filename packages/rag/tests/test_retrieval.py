import asyncio

import pytest

from evidence_reflective_rag.retrieval import DenseRetriever
from evidence_reflective_rag.schemas import IndexStatus, RetrievalHit, RetrievalResult


class _StubEmbeddingClient:
    """返回固定向量的查询客户端，用于确定性控制相似度结果"""

    def __init__(self, vector):
        self.vector = vector

    async def embed(self, texts):
        return [list(self.vector) for _ in texts]


def _retriever(container, vector):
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
    result = asyncio.run(_retriever(container, [1.0, 0.0]).retrieve(kb.id, "alpha"))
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
    result = asyncio.run(_retriever(container, [1.0, 0.0]).retrieve(kb.id, "anything"))
    assert result.index_version_id is None
    assert result.hits == []


def test_retrieve_rejects_invalid_index_version(container):
    first = container.repository.create_knowledge_base("First")
    second = container.repository.create_knowledge_base("Second")
    retriever = _retriever(container, [1.0, 0.0])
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
        _retriever(container, [1.0, 0.0]).retrieve(kb.id, "q", index_version_id=v1)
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
    result = asyncio.run(_retriever(container, [1.0, 0.0]).retrieve(kb.id, "q", top_k=2))
    assert [hit.rank for hit in result.hits] == [1, 2]
    assert [hit.text for hit in result.hits] == ["alpha", "beta"]


def test_fuse_query_results_deduplicates_and_reranks_hits(container):
    retriever = _retriever(container, [1.0, 0.0])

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
