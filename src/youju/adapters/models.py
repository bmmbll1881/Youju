"""模型后端适配器：Ollama 只是「方便调试」的一个实现，不是架构约束。

业务代码只认 ``EmbeddingProvider`` / ``ChatProvider`` / ``RerankProvider`` 三个端口。
生产把 ``YOUJU_MODEL_BACKEND=openai-compatible`` 指向 vLLM / TEI / 企业推理网关即可，
不需要改任何一行领域或 API 代码；Ollama 容器也只在 compose 的 debug profile 里启动。
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from youju.config import Settings
from youju.ports import ChatProvider, EmbeddingProvider, RerankProvider


class ModelError(RuntimeError):
    """模型服务不可用或返回契约不符；上层据此降级或拒答。"""


async def _post_json(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    attempts: int = 3,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = await client.post(url, json=payload, headers=headers)
            if response.status_code >= 500:
                response.raise_for_status()
            if response.status_code >= 400:
                raise ModelError(f"模型服务拒绝请求 {response.status_code}: {response.text[:200]}")
            return response.json()
        except (httpx.TimeoutException, httpx.NetworkError) as error:
            last_error = error
            if attempt < attempts - 1:
                await asyncio.sleep(0.4 * (2**attempt))
        except httpx.HTTPStatusError as error:
            last_error = error
            if attempt < attempts - 1:
                await asyncio.sleep(0.4 * (2**attempt))
    raise ModelError(f"模型服务调用失败：{url}：{last_error}") from last_error


def _validate_vectors(vectors: list[Any], expected_count: int) -> list[list[float]]:
    """只校验条数与**批内**维度一致；实际维度由运行时返回值决定。

    维度自适应由 Store 按「模型 + 实际维度」分表实现（``postgres.ensure_chunk_table``），
    因此这里不再把向量维度与配置里的声明值硬绑定。
    """
    if len(vectors) != expected_count:
        raise ModelError(f"嵌入条数不符：期望 {expected_count}，收到 {len(vectors)}")
    result: list[list[float]] = []
    dimension: int | None = None
    for vector in vectors:
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise ModelError(f"同一批嵌入维度不一致：{dimension} vs {len(vector)}")
        result.append([float(value) for value in vector])
    return result


class OllamaEmbeddingProvider:
    """Ollama 原生 HTTP API：POST /api/embed。"""

    def __init__(self, client: httpx.AsyncClient, base_url: str, model: str, dimensions: int):
        self.client = client
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": list(texts), "truncate": True}
        data = await _post_json(self.client, f"{self.base_url}/api/embed", payload)
        return _validate_vectors(data.get("embeddings", []), len(texts))


class OllamaChatProvider:
    """Ollama 原生 HTTP API：POST /api/chat，format=json 约束结构化输出。"""

    def __init__(self, client: httpx.AsyncClient, base_url: str, model: str):
        self.client = client
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def complete_json(self, *, system: str, user: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        data = await _post_json(self.client, f"{self.base_url}/api/chat", payload)
        content = data.get("message", {}).get("content", "")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as error:
            raise ModelError("Ollama 返回的不是合法 JSON") from error
        if not isinstance(parsed, dict):
            raise ModelError("Ollama 返回 JSON 不是对象")
        return parsed


class OpenAICompatibleEmbeddingProvider:
    """OpenAI 协议：POST /embeddings，可指向任意兼容网关。"""

    # 多数网关对单次 input 条数有上限（百炼 text-embedding-v4 是 10 条），
    # 超限直接 400，所以按批切分由客户端负责。
    BATCH_SIZE = 10

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int,
        batch_size: int = BATCH_SIZE,
    ):
        self.client = client
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._dimensions = dimensions
        self._batch_size = max(1, batch_size)

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            embeddings.extend(await self._embed_batch(texts[start : start + self._batch_size]))
        return _validate_vectors(embeddings, len(texts))

    async def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self.model, "input": list(texts)}
        # 网关的嵌入模型通常默认返回最大维度（如 3072），要做维表兼容或省钱时
        # 得显式截断。0 表示不传，按服务返回值建表。
        if self._dimensions > 0:
            payload["dimensions"] = self._dimensions
        data = await _post_json(
            self.client,
            f"{self.base_url}/embeddings",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
        embeddings = [item["embedding"] for item in items]
        return _validate_vectors(embeddings, len(texts))


class OpenAICompatibleChatProvider:
    """OpenAI 协议：POST /chat/completions + json_object 响应格式。"""

    def __init__(self, client: httpx.AsyncClient, base_url: str, api_key: str, model: str):
        self.client = client
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    async def complete_json(self, *, system: str, user: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        data = await _post_json(
            self.client,
            f"{self.base_url}/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        content = data["choices"][0]["message"]["content"]
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as error:
            raise ModelError("推理网关返回的不是合法 JSON") from error
        if not isinstance(parsed, dict):
            raise ModelError("推理网关返回 JSON 不是对象")
        return parsed


class TEIRerankProvider:
    """可选精排：Text Embeddings Inference / bge-reranker HTTP 服务。

    TEI 的 rerank 接口返回的是**原始 logits**（bge-reranker-v2-m3 大致在 ±10），
    与余弦分不同量纲，直接套 ``0.20`` 这种阈值等于瞎猜。这里统一用 sigmoid 归一到
    ``(0, 1)``：口播是「相关概率」，门控阈值才有可解释的标定基线。
    换 reranker 仍然要重新标定阈值——归一化只解决量纲，不解决分布。
    """

    def __init__(self, client: httpx.AsyncClient, url: str):
        self.client = client
        self.url = url

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        data = await _post_json(self.client, self.url, {"query": query, "texts": list(texts)})
        scores = [0.0] * len(texts)
        for position, item in enumerate(data):
            index = item.get("index", position) if isinstance(item, dict) else position
            value = item.get("score", 0.0) if isinstance(item, dict) else float(item)
            if isinstance(index, int) and 0 <= index < len(scores):
                scores[index] = _sigmoid(float(value))
        return scores


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-min(value, 60.0)))
    exponent = math.exp(max(value, -60.0))
    return exponent / (1.0 + exponent)


DASHSCOPE_RERANK_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
)


def _clamp_probability(value: float) -> float:
    return max(0.0, min(1.0, value))


def _parse_rerank_scores(results: Any, count: int, *, label: str) -> list[float]:
    if not isinstance(results, list):
        raise ModelError(f"{label}返回格式不合法：缺少结果列表")
    scores = [0.0] * count
    for item in results:
        if not isinstance(item, dict):
            raise ModelError(f"{label}返回格式不合法：结果条目非对象")
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ModelError(f"{label}返回格式不合法：index 必须为整数")
        if not (0 <= index < count):
            continue
        raw_value = item.get("relevance_score", item.get("score"))
        if raw_value is None or isinstance(raw_value, bool):
            raise ModelError(f"{label}返回格式不合法：缺少有效相关分")
        try:
            score = float(raw_value)
        except (TypeError, ValueError) as error:
            raise ModelError(f"{label}返回格式不合法：相关分无法解析") from error
        if not math.isfinite(score):
            raise ModelError(f"{label}返回格式不合法：相关分非有限数")
        scores[index] = _clamp_probability(score)
    return scores


class DashScopeRerankProvider:
    """阿里云百炼原生文本排序接口（如 gte-rerank-v2）。

    百炼返回的 ``relevance_score`` 已是 ``[0, 1]`` 归一化相关分，不可再套 sigmoid，
    否则分值会被压到 ``[0.5, 0.73]`` 导致门控 ``min_margin`` 失真。
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        model: str,
        url: str = DASHSCOPE_RERANK_URL,
    ):
        self.client = client
        self.api_key = api_key
        self.model = model
        self.url = url

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        payload = {
            "model": self.model,
            "input": {"query": query, "documents": list(texts)},
            "parameters": {"return_documents": False, "top_n": len(texts)},
        }
        data = await _post_json(
            self.client,
            self.url,
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        output = data.get("output") if isinstance(data, dict) else None
        results = output.get("results") if isinstance(output, dict) else None
        return _parse_rerank_scores(results, len(texts), label="百炼精排 output.results ")


class OpenAICompatibleRerankProvider:
    """扁平兼容精排接口（百炼 qwen3-rerank /compatible-api/v1/reranks、vLLM /v1/rerank 等）。

    ``relevance_score`` 已在 ``[0, 1]`` 区间，直接截断保护而不重复 sigmoid。
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        url: str,
        api_key: str,
        model: str,
    ):
        self.client = client
        self.url = url
        self.api_key = api_key
        self.model = model

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        payload = {
            "model": self.model,
            "query": query,
            "documents": list(texts),
            "top_n": len(texts),
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        data = await _post_json(self.client, self.url, payload, headers=headers)
        results = data.get("results") if isinstance(data, dict) else None
        return _parse_rerank_scores(results, len(texts), label="兼容精排 results ")


def _build_rerank(client: httpx.AsyncClient, settings: Settings) -> RerankProvider | None:
    backend = settings.rerank_backend
    if backend == "tei":
        return TEIRerankProvider(client, settings.rerank_url) if settings.rerank_url else None

    if backend == "dashscope":
        if not settings.rerank_model and not settings.rerank_url:
            return None
        if not settings.rerank_model:
            raise ModelError("YOUJU_RERANK_MODEL 未配置，无法使用 dashscope 精排后端")
        api_key_secret = settings.rerank_api_key or settings.openai_api_key
        api_key = api_key_secret.get_secret_value() if api_key_secret else ""
        if not api_key:
            raise ModelError(
                "YOUJU_RERANK_API_KEY 或 YOUJU_OPENAI_API_KEY 未配置，无法使用 dashscope 精排后端"
            )
        return DashScopeRerankProvider(
            client,
            api_key=api_key,
            model=settings.rerank_model,
            url=settings.rerank_url or DASHSCOPE_RERANK_URL,
        )

    if not settings.rerank_url and not settings.rerank_model:
        return None
    if not settings.rerank_url:
        raise ModelError("YOUJU_RERANK_URL 未配置，无法使用 openai-compatible 精排后端")
    if not settings.rerank_model:
        raise ModelError("YOUJU_RERANK_MODEL 未配置，无法使用 openai-compatible 精排后端")
    api_key_secret = settings.rerank_api_key or settings.openai_api_key
    api_key = api_key_secret.get_secret_value() if api_key_secret else ""
    return OpenAICompatibleRerankProvider(
        client,
        url=settings.rerank_url,
        api_key=api_key,
        model=settings.rerank_model,
    )


@dataclass
class ModelBundle:
    embedding: EmbeddingProvider
    chat: ChatProvider
    rerank: RerankProvider | None
    client: httpx.AsyncClient

    async def aclose(self) -> None:
        await self.client.aclose()


def build_models(settings: Settings) -> ModelBundle:
    """按配置装配模型后端；生产不需要 Ollama。"""
    client = httpx.AsyncClient(timeout=settings.model_timeout_seconds)
    if settings.model_backend == "ollama":
        embedding: EmbeddingProvider = OllamaEmbeddingProvider(
            client,
            settings.ollama_base_url,
            settings.embedding_model,
            settings.embedding_dimensions,
        )
        chat: ChatProvider = OllamaChatProvider(
            client, settings.ollama_base_url, settings.chat_model
        )
    else:
        base_url = settings.openai_base_url or "https://api.openai.com/v1"
        api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
        if not api_key:
            raise ModelError("YOUJU_OPENAI_API_KEY 未配置，无法使用 openai-compatible 后端")
        embedding = OpenAICompatibleEmbeddingProvider(
            client,
            base_url,
            api_key,
            settings.embedding_model,
            settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
        )
        chat = OpenAICompatibleChatProvider(client, base_url, api_key, settings.chat_model)

    rerank = _build_rerank(client, settings)
    return ModelBundle(embedding=embedding, chat=chat, rerank=rerank, client=client)
