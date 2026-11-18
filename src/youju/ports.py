"""端口与领域 DTO：业务只依赖这里的 Protocol，适配器可替换。

这是「零依赖是伪需求」之后真正需要的抽象层：换向量库、换模型后端、换原件存储实现、
换解析器都只改 ``adapters/``，可溯源域与 API 一行不动。
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

CHUNK_ID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")

Route = Literal["answer", "abstain", "clarify"]
FailureType = Literal[
    "no_evidence",
    "low_score",
    "low_margin",
    "missing_entity",
    "time_conflict",
    "no_value",
    "verification_failed",
    "incomplete_answer",
    "upstream_error",
    "dimension_mismatch",
    "model_mismatch",
]


class DimensionMismatch(ValueError):
    """查询向量维度与激活索引的嵌入模型维度不一致；上层据此给出明确拒答原因。"""


class UpstreamError(RuntimeError):
    """解析/嵌入/生成服务不可用。摄取阶段抛出时，旧索引仍然在用，不该报 400。"""


class ModelIdentityMismatch(ValueError):
    """维度相同但**嵌入模型不同**：向量空间不可比，必须拒绝混用。

    只校验维度是不够的：两个 1024 维模型（比如 qwen3-embedding:0.6b 与另一个
    1024 维模型）产出的向量落在完全不同的空间里，余弦相似度没有任何意义，
    而门控阈值又是按余弦标定的——混用等于让「答 / 拒答」判定随机化。
    """


@dataclass(frozen=True)
class TenantContext:
    tenant_id: str
    key_label: str
    trace_id: str = ""


@dataclass(frozen=True)
class SourceRef:
    document_id: str
    filename: str
    page_no: int | None = None
    char_start: int = 0
    char_end: int = 0
    heading_path: str = ""
    bbox: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "page_no": self.page_no,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "heading_path": self.heading_path,
            "bbox": self.bbox,
        }


@dataclass(frozen=True)
class ParsedBlock:
    text: str
    heading_path: str = ""
    page_no: int | None = None
    char_start: int = 0
    char_end: int = 0
    bbox: dict[str, float] | None = None
    kind: Literal["text", "table", "heading"] = "text"


@dataclass(frozen=True)
class ChunkDraft:
    """待写入的块。

    ``level`` 区分父子检索的两级：``parent`` 只作为返回给模型的上下文单元，
    ``child`` 才是参与向量/词法匹配的单位；``flat`` 表示没开父子检索的单级块。
    ``parent_id`` 直接指向父块的 ``chunk_id``（插入前先在进程内生成，不依赖数据库默认值）。
    """

    text: str
    ordinal: int
    document_id: str
    source: SourceRef
    level: str = "flat"
    chunk_id: str = ""
    parent_id: str | None = None

    def __post_init__(self) -> None:
        """块 id 由「文档 + 序号 + 文本」推导，不用随机 uuid。

        随机 id 会让检索里 `ORDER BY score, id` 的同分次序每次都不一样，
        评测结果随之抖动（实测 faithfulness 在两次运行间 60/64 ↔ 61/64）；
        确定性 id 顺手让「同文档重导」变成幂等写。
        """
        if not self.chunk_id:
            derived = uuid.uuid5(
                CHUNK_ID_NAMESPACE, f"{self.document_id}|{self.ordinal}|{self.text}"
            )
            object.__setattr__(self, "chunk_id", str(derived))


@dataclass(frozen=True)
class QuerySpec:
    """一次检索的查询：改写后的文本 + 它对应的向量。"""

    text: str
    vector: list[float]


@dataclass(frozen=True)
class SearchOptions:
    """检索参数。通道权重与 BM25 参数可配，是为了让阈值能被评测数据标定而不是拍脑袋。"""

    top_k: int = 8
    candidates_per_channel: int = 40
    rrf_k: int = 60
    weight_dense: float = 1.0
    weight_lexical: float = 1.0
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    # 当前配置的嵌入模型标识（``backend:model``）；非空时与激活索引比对，
    # 维度相同但模型不同也要拒绝——向量空间不可比，比维度更根本。
    embedding_model: str = ""


@dataclass(frozen=True)
class Evidence:
    """返回给生成与审计的证据单元（父块或单级块）。

    分数量纲刻意分开存：``dense_score`` 是余弦，``lexical_score`` 是 BM25，
    ``fused_score`` 是 RRF，``rerank_score`` 是精排模型的 sigmoid 概率。
    门控按通道选精排、余弦或问题内容词覆盖率；BM25 原始分数不参与门控。
    """

    citation_id: str
    chunk_id: str
    text: str
    source: SourceRef
    dense_score: float
    fused_score: float = 0.0
    channels: tuple[str, ...] = ()
    lexical_score: float = 0.0
    rerank_score: float | None = None
    level: str = "flat"
    # 审计标签；新证据自动推导，旧缓存缺省时按精排分是否存在回退为 rerank/dense。
    gate_signal: str | None = None

    def __post_init__(self) -> None:
        if self.gate_signal is None:
            signal = "dense"
            if self.rerank_score is not None:
                signal = "rerank"
            elif self.channels and "dense" not in self.channels and "bm25" in self.channels:
                signal = "lexical"
            object.__setattr__(self, "gate_signal", signal)

    @property
    def gate_score(self) -> float:
        """精排或余弦分的兼容视图；不含依赖问题文本的词法覆盖率。"""
        return self.rerank_score if self.rerank_score is not None else self.dense_score

    def with_rerank(self, score: float) -> Evidence:
        # 用 replace 而不是手写全字段：以后加字段不会在这里被悄悄丢掉。
        return replace(self, rerank_score=score, gate_signal=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_id": self.citation_id,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source.to_dict(),
            "dense_score": round(self.dense_score, 6),
            "lexical_score": round(self.lexical_score, 6),
            "fused_score": round(self.fused_score, 6),
            "rerank_score": None if self.rerank_score is None else round(self.rerank_score, 6),
            "gate_score": round(self.gate_score, 6),
            "gate_signal": self.gate_signal,
            "channels": list(self.channels),
            "level": self.level,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Evidence:
        """``to_dict`` 的逆操作，用于缓存命中时把证据快照还原成对象。

        只读缓存响应是「有答案没证据」，引用无法逐条显示，等于把可溯源降级成
        「请相信这条答案」。所以缓存里存的是完整快照，命中后还原成同样的结构。
        """
        source = payload.get("source") or {}
        return cls(
            citation_id=str(payload.get("citation_id", "")),
            chunk_id=str(payload.get("chunk_id", "")),
            text=str(payload.get("text", "")),
            source=SourceRef(
                document_id=str(source.get("document_id", "")),
                filename=str(source.get("filename", "")),
                page_no=source.get("page_no"),
                char_start=int(source.get("char_start") or 0),
                char_end=int(source.get("char_end") or 0),
                heading_path=str(source.get("heading_path", "")),
                bbox=source.get("bbox"),
            ),
            dense_score=float(payload.get("dense_score") or 0.0),
            fused_score=float(payload.get("fused_score") or 0.0),
            channels=tuple(payload.get("channels") or ()),
            lexical_score=float(payload.get("lexical_score") or 0.0),
            rerank_score=payload.get("rerank_score"),
            level=str(payload.get("level") or "flat"),
            gate_signal=payload.get("gate_signal")
            or ("rerank" if payload.get("rerank_score") is not None else "dense"),
        )


@dataclass(frozen=True)
class Claim:
    text: str
    citations: tuple[str, ...]
    derived: bool = False
    derived_spec: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerificationReport:
    ok: bool
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateDecision:
    route: Route
    reason: str
    failure_type: FailureType | None
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class QueryResult:
    status: Literal["success", "clarify", "abstain", "verification_failed", "error"]
    answer: str | None
    citations: tuple[str, ...]
    evidence: tuple[Evidence, ...]
    route: Route
    reason: str | None
    failure_type: FailureType | None
    run_id: str
    trace_id: str
    usage: dict[str, Any]


@dataclass(frozen=True)
class RunRecord:
    question: str
    route: str
    answer: str | None
    citations: list[str]
    evidence: list[dict[str, Any]]
    failure_type: str | None
    reason: str | None
    trace_id: str
    latency_ms: int
    usage: dict[str, Any]
    kb_id: str | None = None


# ---------------------------------------------------------------- 端口


@runtime_checkable
class EmbeddingProvider(Protocol):
    @property
    def dimensions(self) -> int: ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@runtime_checkable
class ChatProvider(Protocol):
    async def complete_json(self, *, system: str, user: str) -> dict[str, Any]: ...


@runtime_checkable
class RerankProvider(Protocol):
    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]: ...


@runtime_checkable
class DocumentParser(Protocol):
    async def parse(self, content: bytes, filename: str) -> list[ParsedBlock]: ...


@runtime_checkable
class Cache(Protocol):
    async def get_json(self, key: str) -> dict[str, Any] | None: ...

    async def set_json(self, key: str, value: dict[str, Any], ttl: int) -> None: ...

    async def allow(self, key: str, limit_per_minute: int) -> bool: ...


@runtime_checkable
class Store(Protocol):
    def tenant_session(self, tenant: TenantContext) -> AbstractAsyncContextManager[Any]: ...

    async def ping(self) -> bool: ...

    async def bootstrap(self, name: str, api_key: str) -> TenantContext: ...

    async def resolve_api_key(self, raw_key: str) -> TenantContext | None: ...

    async def create_knowledge_base(self, tenant: TenantContext, name: str) -> str: ...

    async def save_document(
        self,
        tenant: TenantContext,
        kb_id: str,
        filename: str,
        content: bytes,
        page_count: int,
    ) -> dict[str, Any]: ...

    async def get_document(
        self, tenant: TenantContext, document_id: str
    ) -> dict[str, Any] | None: ...

    async def list_documents(self, tenant: TenantContext, kb_id: str) -> list[dict[str, Any]]: ...

    async def get_document_bytes(self, tenant: TenantContext, sha256: str) -> bytes: ...

    async def create_index_version(
        self, tenant: TenantContext, kb_id: str, embedding_model: str, dimensions: int
    ) -> str: ...

    async def active_index_version(
        self, tenant: TenantContext, kb_id: str
    ) -> dict[str, Any] | None: ...

    async def cache_token(self, tenant: TenantContext, kb_id: str) -> str:
        """知识库内容指纹：``索引版本:内容代数``。

        缓存键必须带上它，否则文档更新后旧答案会继续命中——「原件可回查」就变成了
        「回查到一份已经不存在的事实」。增量导入不会换索引版本，所以还需要一个
        每次写入都自增的代数（``knowledge_bases.content_epoch``）。
        """
        ...

    async def replace_chunks(
        self,
        tenant: TenantContext,
        index_id: str,
        chunks: Sequence[tuple[ChunkDraft, list[float] | None]],
    ) -> int: ...

    async def publish_document_chunks(
        self,
        tenant: TenantContext,
        index_id: str,
        document_id: str,
        filename: str,
        chunks: Sequence[tuple[ChunkDraft, list[float] | None]],
    ) -> int:
        """单文档原子发布：旧同名版本让位 + 新块写入 + 内容代数推进（同一事务）。

        为什么必须有这一层：解析与嵌入是外部调用，可能失败。若「删旧」发生在准备之前，
        失败就会留下「旧索引已删、新内容未就绪、缓存仍然命中」的空窗。这里把换血
        收敛到准备完成之后的一个事务里，失败即回滚，旧版本继续服务。
        """
        ...

    async def fail_document(self, tenant: TenantContext, document_id: str) -> None: ...

    async def activate_index(
        self,
        tenant: TenantContext,
        index_id: str,
        kb_id: str,
        *,
        promote_document_id: str | None = None,
        filename: str = "",
    ) -> None: ...

    async def hybrid_search(
        self,
        tenant: TenantContext,
        kb_id: str,
        queries: Sequence[QuerySpec],
        options: SearchOptions,
    ) -> list[Evidence]: ...

    async def save_run(self, tenant: TenantContext, record: RunRecord) -> str: ...

    async def get_run(self, tenant: TenantContext, run_id: str) -> dict[str, Any] | None: ...

    async def audit(
        self, tenant: TenantContext, actor: str, action: str, resource: str, trace_id: str
    ) -> None: ...
