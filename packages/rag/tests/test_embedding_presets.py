"""嵌入后端切换：三种 provider 的客户端选择与 provenance 复现。

这些用例全部离线（不访问 Ollama / 云端），只验证"配置 -> 客户端类型/维度"的映射，
确保换成其它模型或后端时不会被硬编码挡住。
"""

import pytest

from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.models import (
    CachedEmbeddingClient,
    DeterministicEmbeddingClient,
    OllamaEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
    embedding_client_for_build,
    embedding_client_for_index,
)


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
