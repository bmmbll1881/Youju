"""远端嵌入不可用时的自动降级：查询与片段一起改用本地确定性向量。

关键点：降级必须是**同一向量空间**——不能拿 1024 维语义索引去算 384 维 n-gram 余弦。
所以这里重算片段向量，并把本次检索标记为 degraded。
"""

import asyncio

import pytest

from evidence_reflective_rag.models import (
    DeterministicEmbeddingClient,
    EmbeddingProviderUnavailable,
)
from evidence_reflective_rag.retrieval import DenseRetriever

DIM = 16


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
            "embedding_dimensions": DIM,
            "embedding_backend": "deterministic",
            "embedding_algorithm": DeterministicEmbeddingClient.ALGORITHM,
        },
        [],
        2,
    )
    # 片段向量用确定性客户端算，这样"正常路径"与"降级路径"应给出完全一致的排序
    vectors = DeterministicEmbeddingClient(DIM).embed_sync(["alpha", "beta"])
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


def _retriever(container, **overrides):
    settings = container.settings.model_copy(update=overrides) if overrides else container.settings
    return DenseRetriever(
        container.repository,
        settings,
        embedding_client_factory=lambda settings, config: _FailingClient(),
    )


def test_falls_back_to_deterministic_vectors(container):
    kb = _corpus(container)
    result = asyncio.run(_retriever(container).retrieve(kb.id, "alpha"))

    assert result.degraded_embedding is True
    assert result.hits, "降级后仍应返回命中，而不是空结果"
    assert result.hits[0].text == "alpha"


def test_degraded_hits_are_ranked_consistently(container):
    """降级路径与正常确定性路径应给出同样的排序（同一向量空间、同一逻辑）。"""
    kb = _corpus(container, "Parity")
    degraded = asyncio.run(_retriever(container).retrieve(kb.id, "beta"))

    normal_retriever = DenseRetriever(container.repository, container.settings)
    normal = asyncio.run(normal_retriever.retrieve(kb.id, "beta"))

    assert normal.degraded_embedding is False
    assert [hit.text for hit in degraded.hits] == [hit.text for hit in normal.hits]
    for left, right in zip(degraded.hits, normal.hits, strict=True):
        assert left.dense_score == pytest.approx(right.dense_score, rel=1e-6)


def test_fallback_can_be_disabled(container):
    kb = _corpus(container, "Strict")
    retriever = _retriever(container, embedding_fallback="error")

    with pytest.raises(EmbeddingProviderUnavailable):
        asyncio.run(retriever.retrieve(kb.id, "alpha"))


def test_degraded_matrix_is_cached_per_index_version(container, monkeypatch):
    kb = _corpus(container, "Cached")
    retriever = _retriever(container)
    counter = {"calls": 0}
    original = retriever.repository.load_dense_chunks

    def counting(index_id):
        counter["calls"] += 1
        return original(index_id)

    monkeypatch.setattr(retriever.repository, "load_dense_chunks", counting)

    asyncio.run(retriever.retrieve(kb.id, "alpha"))
    asyncio.run(retriever.retrieve(kb.id, "beta"))

    assert counter["calls"] == 1
