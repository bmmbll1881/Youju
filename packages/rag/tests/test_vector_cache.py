"""向量缓存：避免每次查询重读并 JSON 解析全表 embedding。

用计数包装 repository.load_dense_chunks 来证明"第二次查询不再读表"，
并验证缓存开关、语料上限与失效接口。
"""

import asyncio

import pytest

from evidence_reflective_rag.retrieval import DenseRetriever
from evidence_reflective_rag.schemas import RetrievalHit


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


def _retriever(container, vector, **overrides):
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
    retriever = _retriever(container, [1.0, 0.0, 0.0, 0.0])
    counter = _count_loads(retriever, monkeypatch)

    first = asyncio.run(retriever.retrieve(kb.id, "片段0"))
    second = asyncio.run(retriever.retrieve(kb.id, "片段1"))

    assert counter["calls"] == 1, "第二次查询不应再读表"
    assert [hit.rank for hit in first.hits] == [hit.rank for hit in second.hits]


def test_cache_can_be_disabled(container, monkeypatch):
    kb = _build_corpus(container, "CacheOff")
    retriever = _retriever(container, [1.0, 0.0, 0.0, 0.0], enable_vector_cache=False)
    counter = _count_loads(retriever, monkeypatch)

    asyncio.run(retriever.retrieve(kb.id, "片段0"))
    asyncio.run(retriever.retrieve(kb.id, "片段0"))

    assert counter["calls"] == 2


def test_oversized_corpus_is_not_cached(container, monkeypatch):
    kb = _build_corpus(container, "TooBig", count=4)
    retriever = _retriever(container, [1.0, 0.0, 0.0, 0.0], vector_cache_max_chunks=2)
    counter = _count_loads(retriever, monkeypatch)

    asyncio.run(retriever.retrieve(kb.id, "片段0"))
    asyncio.run(retriever.retrieve(kb.id, "片段0"))

    assert counter["calls"] == 2


def test_cached_and_uncached_paths_return_the_same_scores(container):
    kb = _build_corpus(container, "Parity")
    vector = [0.6, 0.8, 0.0, 0.0]

    cached = asyncio.run(_retriever(container, vector).retrieve(kb.id, "片段0"))
    uncached = asyncio.run(
        _retriever(container, vector, enable_vector_cache=False).retrieve(kb.id, "片段0")
    )

    assert [hit.text for hit in cached.hits] == [hit.text for hit in uncached.hits]
    for left, right in zip(cached.hits, uncached.hits, strict=True):
        assert left.dense_score == pytest.approx(right.dense_score, rel=1e-6)


def test_invalidate_cache_forces_reload(container, monkeypatch):
    kb = _build_corpus(container, "Invalidate")
    retriever = _retriever(container, [1.0, 0.0, 0.0, 0.0])
    counter = _count_loads(retriever, monkeypatch)

    asyncio.run(retriever.retrieve(kb.id, "片段0"))
    retriever.invalidate_cache()
    asyncio.run(retriever.retrieve(kb.id, "片段0"))

    assert counter["calls"] == 2


def test_cache_is_keyed_per_index_version(container, monkeypatch):
    """同一知识库重建索引后是新的 index_version，必须各建一份快照。"""
    kb = _build_corpus(container, "Versions", count=2)
    retriever = _retriever(container, [1.0, 0.0, 0.0, 0.0])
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
    result = asyncio.run(_retriever(container, [1.0, 0.0, 0.0, 0.0]).retrieve(kb.id, "片段0"))
    assert isinstance(result.hits[0], RetrievalHit)
    assert 0.0 <= result.hits[0].dense_score <= 1.0
