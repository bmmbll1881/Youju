"""Embedding 客户端与答案生成器：多后端适配、降级与向量缓存。

工程化要点（面试知识点）
------------------------
- **SecretStr 解耦**：API Key 从 ``Settings`` 以 SecretStr 保存，构造客户端时
  统一经 ``_embedding_api_key`` 解包，避免把掩码字符串当作真实密钥发出。
- **透明代理缓存**：``CachedEmbeddingClient`` 转发 ``backend`` / ``last_backend``
  / ``fallback``，调用方无需感知缓存层；缓存键含后端 + 模型，避免向量空间串用。
- **统一异常与结构化日志**：``EmbeddingProviderUnavailable`` 来自 errors.py
  （保持 RuntimeError 兼容），降级告警改用结构化日志而非 print(stderr)。
"""

import asyncio
import hashlib
import json
import math
import threading
import unicodedata
from collections import OrderedDict
from enum import StrEnum
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from .errors import EmbeddingProviderUnavailable
from .observability import get_logger
from .schemas import EvidenceSet

# 知识点：结构化日志替代 print(stderr)——降级告警带级别/上下文，可被采集与按字段检索。
_log = get_logger(__name__)


class EmbeddingBackend(StrEnum):
    """Embedding 后端类型枚举"""

    DETERMINISTIC = "deterministic"
    OPENAI_COMPATIBLE = "openai-compatible"
    OLLAMA = "ollama"


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def _embedding_api_key(settings: Any) -> str | None:
    """读取嵌入 API Key 明文：兼容 SecretStr 与裸 str 两种配置对象。

    知识点：SecretStr 必须显式 ``get_secret_value()`` 才能用于 Authorization 头，
    这层封装让客户端构造逻辑与「配置怎么存密钥」解耦。
    """
    getter = getattr(settings, "secret", None)
    if callable(getter):
        return getter("embedding_api_key")
    value = getattr(settings, "embedding_api_key", None)
    if value is None:
        return None
    return value.get_secret_value() if hasattr(value, "get_secret_value") else str(value)


def _open_url(request: Request, timeout: float):
    """发起请求。

    访问本机地址（Ollama / 本地 vLLM）时**绕过代理**：开发机常带
    ``HTTP_PROXY=http://127.0.0.1:xxxx``，``urlopen`` 会把 localhost 请求也转给代理，
    结果是 502 Bad Gateway 而不是「连不上」，非常难排查。
    """
    host = (urlparse(request.full_url).hostname or "").lower()
    if host in _LOCAL_HOSTS:
        return build_opener(ProxyHandler({})).open(request, timeout=timeout)
    return urlopen(request, timeout=timeout)


class EmbeddingClient(Protocol):
    """Embedding 客户端协议，统一接口约束"""

    backend: EmbeddingBackend

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class DeterministicEmbeddingClient:
    """
    确定性字符 n-gram 特征向量（离线、可复现）。

    它保留文本局部字符重合度，适合小型离线 Demo 和测试；它不是
    语义 Embedding，不能替代生产环境中的语言模型向量。
    """

    backend = EmbeddingBackend.DETERMINISTIC
    ALGORITHM = "char-ngram-v1"
    LEGACY_ALGORITHM = "sha256-hash-v1"

    def __init__(self, dim: int = 384, algorithm: str = ALGORITHM):
        if dim < 1:
            raise ValueError("embedding dimension must be positive")
        if algorithm not in {self.ALGORITHM, self.LEGACY_ALGORITHM}:
            raise ValueError(f"unsupported deterministic embedding algorithm: {algorithm}")
        self.dim = dim
        self.algorithm = algorithm
        self.last_backend: EmbeddingBackend | None = None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.last_backend = self.backend if texts else None
        return await asyncio.to_thread(self._embed_sync, texts)

    def embed_sync(self, texts: list[str]) -> list[list[float]]:
        """同步入口：供检索降级路径在同一线程内批量重算片段向量。"""
        self.last_backend = self.backend if texts else None
        return self._embed_sync(texts)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        """按索引记录的算法生成向量，避免新旧索引向量空间混用。"""
        if self.algorithm == self.LEGACY_ALGORITHM:
            return [self._legacy_hash_vector(text) for text in texts]

        result: list[list[float]] = []
        ngram_weights = ((1, 0.25), (2, 0.5), (3, 1.0), (4, 1.25))

        for text in texts:
            normalized = "".join(
                char for char in unicodedata.normalize("NFKC", text).lower() if not char.isspace()
            )
            vector = [0.0] * self.dim

            for size, weight in ngram_weights:
                for start in range(max(0, len(normalized) - size + 1)):
                    gram = normalized[start : start + size]
                    digest = hashlib.sha256(gram.encode("utf-8")).digest()
                    bucket = int.from_bytes(digest[:4], "big") % self.dim
                    sign = 1.0 if digest[4] & 1 else -1.0
                    vector[bucket] += sign * weight

            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            result.append(vector)

        return result

    def _legacy_hash_vector(self, text: str) -> list[float]:
        """兼容旧的整段文本哈希向量索引。"""
        if text == "":
            return [0.0] * self.dim
        seed = hashlib.sha256(text.encode("utf-8")).digest()
        values: list[float] = []
        counter = 0
        while len(values) < self.dim:
            block = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
            values.extend(
                int.from_bytes(block[offset : offset + 4], "big") / 4294967295.0 * 2.0 - 1.0
                for offset in range(0, len(block), 4)
            )
            counter += 1
        values = values[: self.dim]
        norm = math.sqrt(sum(value * value for value in values))
        return [value / norm for value in values] if norm else [0.0] * self.dim


class OpenAICompatibleEmbeddingClient:
    """
    兼容 OpenAI Embeddings API 的客户端，支持可选的降级回退机制。
    当远程调用失败或 API Key 缺失时，可回退到 fallback 客户端。

    参数说明：
    - ``send_dimensions``：是否在请求里带 ``dimensions``。OpenAI 原生接口支持，
      但不少兼容网关（DashScope / SiliconFlow / 本地 vLLM）会直接报错，
      因此默认关闭；维度以实际返回为准并做校验。
    - ``batch_size``：单次请求的最大条数，避免超长文档触发接口上限。
    """

    backend = EmbeddingBackend.OPENAI_COMPATIBLE

    def __init__(
        self,
        dim: int = 384,
        api_key: str | None = None,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 15.0,
        fallback: EmbeddingClient | None = None,
        allow_fallback: bool = True,
        send_dimensions: bool = False,
        batch_size: int = 64,
    ):
        if dim < 1:
            raise ValueError("embedding dimension must be positive")
        if batch_size < 1:
            raise ValueError("embedding batch_size must be positive")
        self.dim = dim
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.send_dimensions = send_dimensions
        self.batch_size = batch_size
        # 未指定 fallback 且允许回退时，默认使用确定性客户端
        self.fallback = fallback or (DeterministicEmbeddingClient(dim) if allow_fallback else None)
        self.allow_fallback = allow_fallback
        self.last_backend: EmbeddingBackend | None = None
        self._fallback_warned = False

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            self.last_backend = None
            return []
        if not self.api_key:
            return await self._fallback_or_raise(texts, "embedding API key is not configured")
        try:
            vectors = await asyncio.to_thread(self._embed_remote, texts)
        except ValueError:
            # 维度/条数不匹配属于配置错误：降级到本地向量会悄悄污染索引，直接抛出
            raise
        except Exception as exc:  # noqa: BLE001 - 远端 embedding 异常需统一回退或抛出需
            return await self._fallback_or_raise(texts, "embedding provider request failed", exc)
        self.last_backend = self.backend
        return vectors

    async def _fallback_or_raise(
        self, texts: list[str], message: str, cause: Exception | None = None
    ) -> list[list[float]]:
        """尝试回退到 fallback 客户端，不允许回退则抛出异常"""
        if not self.allow_fallback or self.fallback is None:
            raise EmbeddingProviderUnavailable(message) from cause
        # 静默降级最容易踩注意：用户以为用了语义模型，实际索引里是字符 n-gram 向量。
        # 这里显式告警（只提示一次），索引 provenance 也会如实记录 deterministic。
        if not self._fallback_warned:
            self._fallback_warned = True
            _log.warning(
                "远端 Embedding 不可用（%s），已降级为本地确定性向量；"
                "索引将以字符 n-gram 记录，语义检索能力会明显下降。",
                message,
                extra={"event": "embedding_fallback", "reason": message},
            )
        vectors = await self.fallback.embed(texts)
        self.last_backend = self.fallback.backend
        return vectors

    def _embed_remote(self, texts: list[str]) -> list[list[float]]:
        """分批调用远程 Embedding API，逐批校验返回形状与维度。"""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self.model, "input": texts}
        if self.send_dimensions:
            payload["dimensions"] = self.dim
        request = Request(
            f"{self.base_url}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:  # 4xx/5xx 带上响应体，便于定位是 Key、模型名还是参数问题
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise EmbeddingProviderUnavailable(
                f"embedding provider returned HTTP {exc.code}: {detail}"
            ) from exc

        # 按 index 排序确保顺序与输入一致
        items = sorted(body["data"], key=lambda item: item["index"])
        vectors = [item["embedding"] for item in items]
        if len(vectors) != len(texts):
            raise ValueError(
                f"embedding provider returned {len(vectors)} vectors for {len(texts)} inputs"
            )
        actual_dim = len(vectors[0]) if vectors else 0
        if actual_dim != self.dim:
            raise ValueError(
                f"embedding provider returned dimension {actual_dim}, "
                f"but RAG_EMBEDDING_DIMENSIONS is {self.dim}; "
                f"set RAG_EMBEDDING_DIMENSIONS={actual_dim} and rebuild the index"
            )
        return [[float(value) for value in vector] for vector in vectors]


class OllamaEmbeddingClient:
    """调用本地 Ollama Embedding API 的客户端。

    ``timeout_seconds`` 默认 120：首次请求要把模型加载进内存（4B 模型实测约 90s），
    沿用 30s 会直接超时失败。
    """

    backend = EmbeddingBackend.OLLAMA

    def __init__(self, model: str, base_url: str, dim: int, timeout_seconds: float = 120.0):
        if dim < 1:
            raise ValueError("embedding dimension must be positive")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dim = dim
        self.timeout_seconds = timeout_seconds
        self.last_backend = EmbeddingBackend.OLLAMA

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = await asyncio.to_thread(self._embed_remote, texts)
        except (URLError, OSError, HTTPError, TimeoutError) as exc:
            # 归一化成库内统一异常，检索层才能据此触发「降级为确定性向量」
            raise EmbeddingProviderUnavailable(f"ollama embedding request failed: {exc}") from exc
        if any(len(vector) != self.dim for vector in vectors):
            raise ValueError("Ollama embedding dimension does not match configuration")
        return vectors

    def _embed_remote(self, texts: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _open_url(request, self.timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        return [[float(value) for value in vector] for vector in body["embeddings"]]


class CachedEmbeddingClient:
    """按「后端 + 模型 + 文本哈希」缓存向量，避免重复计费与重复计算。

    透明代理：``backend`` / ``last_backend`` / ``fallback`` 全部转发给被包装的客户端，
    因此调用方（ingestion 的 provenance 记录、检索期的向量空间校验）无需改动。
    """

    def __init__(self, client: EmbeddingClient, max_entries: int = 1024):
        if max_entries < 0:
            raise ValueError("cache size must not be negative")
        self.client = client
        self.backend = client.backend
        self.max_entries = max_entries
        self.hits = 0
        self.misses = 0
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def last_backend(self) -> EmbeddingBackend | None:
        return getattr(self.client, "last_backend", None)

    @property
    def fallback(self) -> EmbeddingClient | None:
        return getattr(self.client, "fallback", None)

    def _key(self, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        model = getattr(self.client, "model", "")
        return f"{self.backend.value}|{model}|{digest}"

    def _lookup(self, key: str) -> list[float] | None:
        with self._lock:
            vector = self._cache.get(key)
            if vector is not None:
                self._cache.move_to_end(key)
                self.hits += 1
            return vector

    def _store(self, key: str, vector: list[float]) -> None:
        with self._lock:
            self._cache[key] = vector
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.max_entries == 0:
            return await self.client.embed(texts)

        keys = [self._key(text) for text in texts]
        results: list[list[float] | None] = [self._lookup(key) for key in keys]

        missing = [index for index, vector in enumerate(results) if vector is None]
        if missing:
            self.misses += len(missing)
            fresh = await self.client.embed([texts[index] for index in missing])
            for index, vector in zip(missing, fresh, strict=True):
                self._store(keys[index], vector)
                results[index] = vector

        return [vector for vector in results if vector is not None]


def embedding_client_for_build(settings: Any) -> EmbeddingClient:
    """根据构建配置创建 Embedding 客户端（用于索引构建）"""
    if settings.embedding_provider == EmbeddingBackend.DETERMINISTIC.value:
        return DeterministicEmbeddingClient(settings.embedding_dimensions)
    if settings.embedding_provider == EmbeddingBackend.OLLAMA.value:
        return OllamaEmbeddingClient(
            model=settings.embedding_model,
            base_url=settings.embedding_base_url,
            dim=settings.embedding_dimensions,
            timeout_seconds=_ollama_timeout(settings),
        )
    client = OpenAICompatibleEmbeddingClient(
        dim=settings.embedding_dimensions,
        api_key=_embedding_api_key(settings),
        model=settings.embedding_model,
        base_url=settings.embedding_base_url,
        timeout_seconds=settings.embedding_timeout_seconds,
        send_dimensions=settings.embedding_send_dimensions,
        batch_size=settings.embedding_batch_size,
    )
    return _wrap_cache(client, settings)


def _ollama_timeout(settings: Any) -> float:
    """Ollama 本地模型首次请求需加载权重，给至少 60s 的余量。"""
    return max(float(settings.embedding_timeout_seconds), 60.0)


def _wrap_cache(client: EmbeddingClient, settings: Any) -> EmbeddingClient:
    """按配置加上向量缓存；缓存键包含后端与模型，避免不同向量空间混用。"""
    if not getattr(settings, "enable_embedding_cache", True):
        return client
    return CachedEmbeddingClient(client, max_entries=settings.embedding_cache_size)


def embedding_client_for_index(settings: Any, index_config: dict[str, Any]) -> EmbeddingClient:
    """
    根据索引已记录的向量空间配置创建查询客户端。
    确保查询时使用的模型和维度与索引构建时一致。
    """
    try:
        backend = EmbeddingBackend(index_config["embedding_backend"])
        dim = int(index_config["embedding_dimensions"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("index version has incomplete embedding provenance") from exc
    if backend is EmbeddingBackend.DETERMINISTIC:
        algorithm = index_config.get(
            "embedding_algorithm",
            DeterministicEmbeddingClient.LEGACY_ALGORITHM,
        )
        return DeterministicEmbeddingClient(dim, algorithm=algorithm)
    if backend is EmbeddingBackend.OPENAI_COMPATIBLE:
        try:
            model = index_config["embedding_model"]
            base_url = index_config["embedding_base_url"]
        except KeyError as exc:
            raise ValueError("index version has incomplete OpenAI embedding provenance") from exc
        # 查询时禁止回退，避免向量空间不一致导致检索结果错误
        return _wrap_cache(
            OpenAICompatibleEmbeddingClient(
                dim=dim,
                api_key=_embedding_api_key(settings),
                model=model,
                base_url=base_url,
                timeout_seconds=settings.embedding_timeout_seconds,
                allow_fallback=False,
                send_dimensions=settings.embedding_send_dimensions,
                batch_size=settings.embedding_batch_size,
            ),
            settings,
        )
    if backend is EmbeddingBackend.OLLAMA:
        try:
            model = index_config["embedding_model"]
            base_url = index_config["embedding_base_url"]
        except KeyError as exc:
            raise ValueError("index version has incomplete Ollama embedding provenance") from exc
        return OllamaEmbeddingClient(
            model=model,
            base_url=base_url,
            dim=dim,
            timeout_seconds=_ollama_timeout(settings),
        )
    raise ValueError("unsupported embedding backend")


class AnswerGenerator(Protocol):
    """答案生成客户端协议，统一接口约束"""

    async def generate(self, question: str, evidence: EvidenceSet) -> str: ...


from .answer import ExtractiveAnswerClient

__all__ = [
    "AnswerGenerator",
    "CachedEmbeddingClient",
    "DeterministicEmbeddingClient",
    "EmbeddingBackend",
    "EmbeddingClient",
    "EmbeddingProviderUnavailable",
    "ExtractiveAnswerClient",
    "OllamaEmbeddingClient",
    "OpenAICompatibleEmbeddingClient",
    "embedding_client_for_build",
    "embedding_client_for_index",
]
