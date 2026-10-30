"""真实语义 Embedding 链路（openai-compatible）的端到端测试。

本机没有可用的 embeddings 服务，所以起一个本地 HTTP stub 模拟 OpenAI
``/v1/embeddings``，验证的是**真实代码路径**：请求体、批量切分、维度校验、
provenance 记录、查询期不降级、以及缓存命中后不再发请求。
stub 的向量是按字符哈希构造的，因此这里不断言语义质量，只断言链路正确。
"""

import asyncio
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest

from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container
from evidence_reflective_rag.models import (
    CachedEmbeddingClient,
    DeterministicEmbeddingClient,
    EmbeddingProviderUnavailable,
    OpenAICompatibleEmbeddingClient,
)

DIM = 16


def _stub_vector(text: str) -> list[float]:
    """按字符累加到固定维度后归一化：相同/相近文本得到相近向量。"""
    vector = [0.0] * DIM
    for index, char in enumerate(text):
        vector[(ord(char) + index) % DIM] += 1.0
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
        embedding_dimensions=DIM,
        embedding_batch_size=2,
        enable_reflection=False,
        **overrides,
    )


def test_openai_client_sends_batches_and_returns_vectors(stub_server):
    client = OpenAICompatibleEmbeddingClient(
        dim=DIM, api_key="k", model="stub-embed-1", base_url=stub_server, batch_size=2
    )
    vectors = asyncio.run(client.embed(["甲", "乙", "丙"]))

    assert len(vectors) == 3
    assert all(len(vector) == DIM for vector in vectors)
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
    assert version.config["embedding_dimensions"] == DIM
    assert version.config["embedding_base_url"] == stub_server

    result = asyncio.run(container.retriever.retrieve(kb.id, "2025年第三季度营业收入是多少？"))
    assert result.hits
    assert "营业收入" in result.hits[0].text


def test_embedding_cache_avoids_duplicate_requests(stub_server):
    inner = OpenAICompatibleEmbeddingClient(
        dim=DIM, api_key="k", model="stub-embed-1", base_url=stub_server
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
        dim=DIM,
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
