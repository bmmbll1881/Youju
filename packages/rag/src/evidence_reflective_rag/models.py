import asyncio
import hashlib
import json
import math
import re
import unicodedata
from enum import StrEnum
from typing import Any, Protocol
from urllib.request import Request, urlopen

from .schemas import EvidenceSet


class EmbeddingBackend(StrEnum):
    """Embedding 后端类型枚举"""

    DETERMINISTIC = "deterministic"
    OPENAI_COMPATIBLE = "openai-compatible"
    OLLAMA = "ollama"


class EmbeddingProviderUnavailable(RuntimeError):
    """Embedding 服务不可用时抛出"""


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
    ):
        if dim < 1:
            raise ValueError("embedding dimension must be positive")
        self.dim = dim
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        # 未指定 fallback 且允许回退时，默认使用确定性客户端
        self.fallback = fallback or (DeterministicEmbeddingClient(dim) if allow_fallback else None)
        self.allow_fallback = allow_fallback
        self.last_backend: EmbeddingBackend | None = None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            self.last_backend = None
            return []
        if not self.api_key:
            return await self._fallback_or_raise(texts, "embedding API key is not configured")
        try:
            vectors = await asyncio.to_thread(self._embed_remote, texts)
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
        vectors = await self.fallback.embed(texts)
        self.last_backend = self.fallback.backend
        return vectors

    def _embed_remote(self, texts: list[str]) -> list[list[float]]:
        """调用远程 Embedding API 并校验返回向量维度"""
        payload = json.dumps({"model": self.model, "input": texts, "dimensions": self.dim}).encode(
            "utf-8"
        )
        request = Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        # 按 index 排序确保顺序与输入一致
        items = sorted(body["data"], key=lambda item: item["index"])
        vectors = [item["embedding"] for item in items]
        if len(vectors) != len(texts) or any(len(vector) != self.dim for vector in vectors):
            raise ValueError("embedding provider returned an unexpected shape")
        return [[float(value) for value in vector] for vector in vectors]


class OllamaEmbeddingClient:
    """调用本地 Ollama Embedding API 的客户端。"""

    backend = EmbeddingBackend.OLLAMA

    def __init__(self, model: str, base_url: str, dim: int):
        if dim < 1:
            raise ValueError("embedding dimension must be positive")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dim = dim
        self.last_backend = EmbeddingBackend.OLLAMA

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = await asyncio.to_thread(self._embed_remote, texts)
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
        with urlopen(request, timeout=30.0) as response:
            body = json.loads(response.read().decode("utf-8"))
        return [[float(value) for value in vector] for vector in body["embeddings"]]


def embedding_client_for_build(settings: Any) -> EmbeddingClient:
    """根据构建配置创建 Embedding 客户端（用于索引构建）"""
    if settings.embedding_provider == EmbeddingBackend.DETERMINISTIC.value:
        return DeterministicEmbeddingClient(settings.embedding_dimensions)
    if settings.embedding_provider == EmbeddingBackend.OLLAMA.value:
        return OllamaEmbeddingClient(
            model=settings.embedding_model,
            base_url=settings.embedding_base_url,
            dim=settings.embedding_dimensions,
        )
    return OpenAICompatibleEmbeddingClient(
        dim=settings.embedding_dimensions,
        api_key=settings.embedding_api_key,
        model=settings.embedding_model,
        base_url=settings.embedding_base_url,
        timeout_seconds=settings.embedding_timeout_seconds,
    )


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
        return OpenAICompatibleEmbeddingClient(
            dim=dim,
            api_key=settings.embedding_api_key,
            model=model,
            base_url=base_url,
            timeout_seconds=settings.embedding_timeout_seconds,
            allow_fallback=False,
        )
    if backend is EmbeddingBackend.OLLAMA:
        try:
            model = index_config["embedding_model"]
            base_url = index_config["embedding_base_url"]
        except KeyError as exc:
            raise ValueError("index version has incomplete Ollama embedding provenance") from exc
        return OllamaEmbeddingClient(model=model, base_url=base_url, dim=dim)
    raise ValueError("unsupported embedding backend")


class AnswerGenerator(Protocol):
    """答案生成客户端协议，统一接口约束"""

    async def generate(self, question: str, evidence: EvidenceSet) -> str: ...


_RE_SENTENCE_END = re.compile(r"[。！？]|[.!?](?:\s+|$)")


def _first_sentence(text: str) -> str:
    """压平空白后取文本的第一句（保留句末标点）；无内容返回空字符串"""
    text = re.sub(r"(?m)^\s*#{1,6}\s+.*$", "", text)
    flattened = re.sub(r"\s+", " ", text).strip()
    if not flattened:
        return ""
    match = _RE_SENTENCE_END.search(flattened)
    if match:
        return flattened[: match.end()].strip()
    return flattened


class ExtractiveAnswerClient:
    """
    抽取式答案客户端（重点是严格遵守输出契约）：
    每个 hit 取首句并追加 [S{rank}]，S 编号映射 EvidenceSet.hits 顺序（S1 = hits[0]）。
    """

    @staticmethod
    async def generate(question: str | EvidenceSet, evidence: EvidenceSet | None = None) -> str:
        if evidence is None:
            evidence = question
        lines = []
        for index, hit in enumerate(evidence.hits, start=1):
            sentence = _first_sentence(hit.text)
            if sentence:
                lines.append(f"{sentence} [S{index}]")
        if not lines:
            return "证据不足。"
        return "\n".join(lines)
