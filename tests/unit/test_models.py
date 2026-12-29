"""单元测试：模型端口适配器的 HTTP 契约、维度自适应与失败处理。"""

from __future__ import annotations

import json

import httpx
import pytest

import youju.adapters.models as models
from tests.support import make_settings
from youju.adapters.models import (
    DASHSCOPE_RERANK_URL,
    DashScopeRerankProvider,
    ModelError,
    OllamaChatProvider,
    OllamaEmbeddingProvider,
    OpenAICompatibleChatProvider,
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleRerankProvider,
    TEIRerankProvider,
    _post_json,
    _validate_vectors,
    build_models,
)
from youju.ports import UpstreamError

pytestmark = pytest.mark.unit


def mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------- 维度自适应


def test_validate_vectors_only_checks_count_and_batch_consistency():
    vectors = _validate_vectors([[1, 2, 3], [4, 5, 6]], 2)
    assert vectors == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    # 维度由运行时返回值决定，不再与配置硬绑定：7 维同样合法
    assert len(_validate_vectors([[1] * 7, [2] * 7], 2)[0]) == 7


def test_validate_vectors_rejects_wrong_count_and_mixed_dimensions():
    with pytest.raises(ModelError, match="嵌入条数不符"):
        _validate_vectors([[1, 2]], 3)
    with pytest.raises(ModelError, match="同一批嵌入维度不一致"):
        _validate_vectors([[1, 2], [1, 2, 3]], 2)


# ---------------------------------------------------------------- Ollama


async def test_ollama_embedding_uses_native_api():
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    async with mock_client(handler) as client:
        provider = OllamaEmbeddingProvider(client, "http://ollama:11434/", "bge-m3", 0)
        vectors = await provider.embed(["甲", "乙"])
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert seen["path"] == "/api/embed"
    assert seen["payload"] == {"model": "bge-m3", "input": ["甲", "乙"], "truncate": True}


@pytest.mark.parametrize("content", ["not-json", "[]"])
async def test_ollama_chat_rejects_invalid_json(content: str):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": content}})

    async with mock_client(handler) as client:
        provider = OllamaChatProvider(client, "http://ollama:11434", "qwen3")
        with pytest.raises(ModelError):
            await provider.complete_json(system="s", user="u")


async def test_ollama_chat_returns_parsed_object():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["format"] == "json"
        assert payload["stream"] is False
        return httpx.Response(200, json={"message": {"content": '{"claims": []}'}})

    async with mock_client(handler) as client:
        provider = OllamaChatProvider(client, "http://ollama:11434", "qwen3")
        result = await provider.complete_json(system="s", user="u")
    assert result == {"claims": []}


# ---------------------------------------------------------------- OpenAI 兼容


async def test_openai_embedding_sorts_by_index_and_sends_bearer():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        assert request.headers["authorization"] == "Bearer secret"
        # 维度未配置（0）时不传 dimensions，交给服务端决定
        assert "dimensions" not in json.loads(request.content)
        return httpx.Response(
            200,
            json={"data": [{"index": 1, "embedding": [3, 4]}, {"index": 0, "embedding": [1, 2]}]},
        )

    async with mock_client(handler) as client:
        provider = OpenAICompatibleEmbeddingProvider(
            client, "https://gateway.internal/v1", "secret", "bge-m3", 0
        )
        vectors = await provider.embed(["a", "b"])
    assert vectors == [[1.0, 2.0], [3.0, 4.0]]


async def test_openai_embedding_sends_configured_dimensions():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["dimensions"] == 1024
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0] * 1024}]})

    async with mock_client(handler) as client:
        provider = OpenAICompatibleEmbeddingProvider(
            client, "https://gateway.internal/v1", "secret", "text-embedding-3-large", 1024
        )
        await provider.embed(["a"])


async def test_openai_embedding_splits_batches_to_respect_gateway_limits():
    """网关单次 input 有上限（百炼 v4 是 10 条），超限 400，必须客户端切批。"""
    batches: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        batches.append(len(payload["input"]))
        assert len(payload["input"]) <= 10
        data = [{"index": i, "embedding": [float(i)]} for i in range(len(payload["input"]))]
        return httpx.Response(200, json={"data": data})

    async with mock_client(handler) as client:
        provider = OpenAICompatibleEmbeddingProvider(
            client, "https://gateway.internal/v1", "secret", "text-embedding-v4", 0
        )
        vectors = await provider.embed([f"t{i}" for i in range(23)])

    assert batches == [10, 10, 3]
    assert len(vectors) == 23


async def test_openai_chat_requests_json_object():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["response_format"] == {"type": "json_object"}
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"claims": []}'}}]})

    async with mock_client(handler) as client:
        provider = OpenAICompatibleChatProvider(
            client, "https://gateway.internal/v1", "secret", "qwen3"
        )
        assert await provider.complete_json(system="s", user="u") == {"claims": []}


def test_build_models_requires_api_key_for_openai_backend():
    with pytest.raises(ModelError, match="YOUJU_OPENAI_API_KEY"):
        build_models(make_settings(model_backend="openai-compatible"))


def test_build_models_selects_backend_and_optional_rerank():
    ollama = build_models(make_settings())
    assert isinstance(ollama.embedding, OllamaEmbeddingProvider)
    assert isinstance(ollama.chat, OllamaChatProvider)
    assert ollama.rerank is None

    gateway = build_models(
        make_settings(
            model_backend="openai-compatible",
            openai_base_url="https://gateway.internal/v1",
            openai_api_key="secret",
            rerank_url="http://tei/rerank",
        )
    )
    assert isinstance(gateway.embedding, OpenAICompatibleEmbeddingProvider)
    assert isinstance(gateway.rerank, TEIRerankProvider)


def test_build_models_selects_dashscope_and_compatible_rerank():
    dashscope = build_models(
        make_settings(
            model_backend="openai-compatible",
            openai_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            openai_api_key="shared-key",
            rerank_backend="dashscope",
            rerank_model="gte-rerank-v2",
        )
    )
    assert isinstance(dashscope.rerank, DashScopeRerankProvider)
    assert dashscope.rerank.api_key == "shared-key"
    assert dashscope.rerank.url == DASHSCOPE_RERANK_URL

    compat = build_models(
        make_settings(
            rerank_backend="openai-compatible",
            rerank_url="https://dashscope.aliyuncs.com/compatible-api/v1/reranks",
            rerank_model="qwen3-rerank",
            rerank_api_key="rerank-secret",
        )
    )
    assert isinstance(compat.rerank, OpenAICompatibleRerankProvider)
    assert compat.rerank.api_key == "rerank-secret"


def test_build_models_validates_rerank_backend_requirements():
    with pytest.raises(ModelError, match="YOUJU_RERANK_API_KEY"):
        build_models(make_settings(rerank_backend="dashscope", rerank_model="gte-rerank-v2"))
    with pytest.raises(ModelError, match="YOUJU_RERANK_MODEL"):
        build_models(make_settings(rerank_backend="dashscope", rerank_url="https://custom/rerank"))
    with pytest.raises(ModelError, match="YOUJU_RERANK_URL"):
        build_models(make_settings(rerank_backend="openai-compatible", rerank_model="qwen3-rerank"))


# ---------------------------------------------------------------- 精排与重试


async def test_tei_rerank_normalizes_dict_payload():
    """TEI 回的是 logits，必须 sigmoid 归一到 (0,1)，否则与余弦阈值不可比。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"index": 1, "score": 2.0}, {"index": 0, "score": -2.0}])

    async with mock_client(handler) as client:
        provider = TEIRerankProvider(client, "http://tei/rerank")
        scores = await provider.rerank("q", ["a", "b"])
    assert scores[0] == pytest.approx(models._sigmoid(-2.0))
    assert scores[1] == pytest.approx(models._sigmoid(2.0))
    assert all(0.0 < score < 1.0 for score in scores)
    assert scores[1] > scores[0]


async def test_tei_rerank_accepts_float_payload():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[0.0, 2.0])

    async with mock_client(handler) as client:
        provider = TEIRerankProvider(client, "http://tei/rerank")
        scores = await provider.rerank("q", ["a", "b"])
    assert scores[0] == pytest.approx(0.5)
    assert scores[1] == pytest.approx(models._sigmoid(2.0))


async def test_tei_rerank_handles_missing_scores_and_empty_input():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"index": 0, "score": 1.0}])

    async with mock_client(handler) as client:
        provider = TEIRerankProvider(client, "http://tei/rerank")
        assert await provider.rerank("q", []) == []
        scores = await provider.rerank("q", ["a", "b"])
    assert scores[0] == pytest.approx(models._sigmoid(1.0))
    assert scores[1] == 0.0  # 缺失条目按 0 兜底，不抛错


async def test_dashscope_rerank_sends_native_payload_and_preserves_scores():
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": 1, "relevance_score": 0.91},
                        {"index": 0, "relevance_score": 0.12},
                    ]
                }
            },
        )

    async with mock_client(handler) as client:
        provider = DashScopeRerankProvider(client, "secret", "gte-rerank-v2")
        assert await provider.rerank("q", []) == []
        scores = await provider.rerank("报销标准", ["无关内容", "差旅报销标准"])

    assert seen["url"] == DASHSCOPE_RERANK_URL
    assert seen["auth"] == "Bearer secret"
    assert seen["payload"] == {
        "model": "gte-rerank-v2",
        "input": {"query": "报销标准", "documents": ["无关内容", "差旅报销标准"]},
        "parameters": {"return_documents": False, "top_n": 2},
    }
    assert scores == [pytest.approx(0.12), pytest.approx(0.91)]


async def test_dashscope_rerank_rejects_malformed_payload():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"output": {}})

    async with mock_client(handler) as client:
        provider = DashScopeRerankProvider(client, "secret", "gte-rerank-v2")
        with pytest.raises(ModelError, match="output.results"):
            await provider.rerank("q", ["a"])


@pytest.mark.parametrize(
    "raw_body",
    [
        '{"output": {"results": [{"index": true, "relevance_score": 0.9}]}}',
        '{"output": {"results": [{"index": 0, "relevance_score": NaN}]}}',
        '{"output": {"results": [{"index": 0, "relevance_score": Infinity}]}}',
        '{"output": {"results": [{"index": 0, "relevance_score": "not-a-number"}]}}',
        '{"output": {"results": [{"index": 0, "relevance_score": true}]}}',
    ],
)
async def test_dashscope_rerank_rejects_non_finite_or_bool_entries(raw_body: str):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=raw_body.encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    async with mock_client(handler) as client:
        provider = DashScopeRerankProvider(client, "secret", "gte-rerank-v2")
        with pytest.raises(ModelError, match="返回格式不合法"):
            await provider.rerank("q", ["a", "b"])


async def test_openai_compatible_rerank_sends_flat_payload():
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": 0.88},
                    {"index": 1, "relevance_score": 0.05},
                ]
            },
        )

    async with mock_client(handler) as client:
        provider = OpenAICompatibleRerankProvider(
            client,
            "https://dashscope.aliyuncs.com/compatible-api/v1/reranks",
            "secret",
            "qwen3-rerank",
        )
        scores = await provider.rerank("营收", ["Q3 营收 100 万", "无关"])

    assert seen["auth"] == "Bearer secret"
    assert seen["payload"] == {
        "model": "qwen3-rerank",
        "query": "营收",
        "documents": ["Q3 营收 100 万", "无关"],
        "top_n": 2,
    }
    assert scores == [pytest.approx(0.88), pytest.approx(0.05)]


async def test_post_json_4xx_fails_fast_without_retry():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    async with mock_client(handler) as client:
        with pytest.raises(ModelError, match="拒绝请求 400"):
            await _post_json(client, "http://svc/x", {}, attempts=3)
    assert calls["n"] == 1


async def test_post_json_retries_5xx_then_succeeds(monkeypatch):
    calls = {"n": 0}

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(models.asyncio, "sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"ok": True})

    async with mock_client(handler) as client:
        result = await _post_json(client, "http://svc/x", {}, attempts=3)
    assert result == {"ok": True}
    assert calls["n"] == 3


async def test_post_json_network_failure_becomes_model_error(monkeypatch):
    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(models.asyncio, "sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    async with mock_client(handler) as client:
        with pytest.raises(ModelError, match="模型服务调用失败"):
            await _post_json(client, "http://svc/x", {}, attempts=2)


def test_model_failure_surfaces_as_upstream_error_not_bad_request():
    """UpstreamError 与 ValueError 是两种语义：前者 503，后者 400。"""
    assert not issubclass(UpstreamError, ValueError)
    assert issubclass(ModelError, RuntimeError)
