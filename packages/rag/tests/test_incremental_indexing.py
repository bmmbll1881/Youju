"""增量索引：内容没变的块不重复调用嵌入服务。

判定依据是「文本哈希 + 向量空间一致」。用计数客户端断言实际发出去的嵌入条数，
而不是只看 chunks 数量。
"""

import asyncio

import pytest

from evidence_reflective_rag.ingestion import IngestionService
from evidence_reflective_rag.models import DeterministicEmbeddingClient, EmbeddingBackend


class _CountingClient:
    """代理真实确定性客户端，记录调用次数与条数。"""

    backend = EmbeddingBackend.DETERMINISTIC

    def __init__(self):
        self.inner = DeterministicEmbeddingClient(384)
        self.calls = 0
        self.texts = 0

    @property
    def last_backend(self):
        return self.inner.last_backend

    @property
    def fallback(self):
        return self.inner

    @property
    def algorithm(self):
        return self.inner.algorithm

    async def embed(self, texts):
        if texts:
            self.calls += 1
            self.texts += len(texts)
        return await self.inner.embed(texts)


@pytest.fixture
def counter(monkeypatch):
    state = _CountingClient()
    monkeypatch.setattr(
        "evidence_reflective_rag.ingestion.embedding_client_for_build",
        lambda settings: state,
    )
    return state


def _kb_with_doc(container, name, content, filename="doc.md"):
    kb = container.repository.create_knowledge_base(name)
    container.ingestion.accept_upload(kb.id, filename, content.encode("utf-8"))
    return kb


CONTENT = "# 财务\n\n2025年第三季度营业收入为100万元。\n\n# 合同\n\n合同未约定自动续约期限。\n"


def test_second_build_reuses_all_vectors(container, counter):
    kb = _kb_with_doc(container, "Reuse", CONTENT)

    first_id = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    first_calls = counter.texts
    assert first_calls > 0

    second_id = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    version = container.repository.get_index_version(second_id)

    assert first_id != second_id
    assert counter.texts == first_calls, "内容未变却重新算了向量"
    assert version.config["reused_chunks"] == version.chunk_count
    assert version.config["embedded_chunks"] == 0


def test_only_new_document_chunks_are_embedded(container, counter):
    kb = _kb_with_doc(container, "Incremental", CONTENT)
    asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    before = counter.texts

    container.ingestion.accept_upload(
        kb.id,
        "extra.md",
        "# 补充\n\n2024年年度营业收入为320万元。\n".encode(),
    )
    version_id = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    version = container.repository.get_index_version(version_id)

    assert counter.texts > before
    assert version.config["embedded_chunks"] == counter.texts - before
    assert version.config["reused_chunks"] > 0
    assert (
        version.config["reused_chunks"] + version.config["embedded_chunks"] == version.chunk_count
    )


def test_switching_embedding_space_recomputes_everything(container, counter, monkeypatch):
    kb = _kb_with_doc(container, "Switch", CONTENT)
    asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    first_total = counter.texts

    # 模拟换了嵌入模型：旧向量不能再复用
    switched = container.settings.model_copy(update={"embedding_model": "other-model"})
    container.ingestion.settings = switched
    version_id = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    version = container.repository.get_index_version(version_id)

    assert counter.texts == first_total + version.chunk_count
    assert version.config["reused_chunks"] == 0
    assert version.config["embedded_chunks"] == version.chunk_count
    assert version.config["embedding_model"] == "other-model"


def test_ingestion_service_is_used_by_repository_flow(container):
    """冒烟：增量逻辑不改变对外契约（仍返回新的版本 id，旧版本可查）。"""
    kb = _kb_with_doc(container, "Contract", CONTENT)
    first = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    second = asyncio.run(container.ingestion.build_index(kb.id, activate=True))

    assert isinstance(container.ingestion, IngestionService)
    assert container.repository.get_index_version(first) is not None
    assert container.repository.get_index_version(second) is not None
    assert container.repository.resolve_active_index(kb.id) == second
