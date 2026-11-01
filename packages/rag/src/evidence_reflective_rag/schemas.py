from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from .ids import new_id

# 1. 枚举类型


class DocumentStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    FAILED = "failed"


class IndexStatus(StrEnum):
    BUILDING = "building"
    ACTIVE = "active"
    INACTIVE = "inactive"
    FAILED = "failed"


class EvidenceDecisionType(StrEnum):
    ANSWER = "answer"
    RETRY = "retry"
    CLARIFY = "clarify"


class Route(StrEnum):
    SUCCESS = "success"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"
    VERIFICATION_FAILED = "verification_failed"


class VerificationStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"


class VerificationIssueType(StrEnum):
    INVALID_CITATION = "invalid_citation"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    NUMERIC_MISMATCH = "numeric_mismatch"
    TEMPORAL_MISMATCH = "temporal_mismatch"


class FailureType(StrEnum):
    AMBIGUOUS_QUESTION = "ambiguous_question"
    CITATION_MISMATCH = "citation_mismatch"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    EVIDENCE_ABSENT = "evidence_absent"
    INSUFFICIENT_COVERAGE = "insufficient_coverage"
    RETRIEVAL_MISS = "retrieval_miss"
    NUMERIC_MISMATCH = "numeric_mismatch"
    TEMPORAL_MISMATCH = "temporal_mismatch"


class ReflectionStrategy(StrEnum):
    DECOMPOSE_MISSING_FACTS = "DECOMPOSE_MISSING_FACTS"
    SEARCH_BY_TIME_CONSTRAINT = "SEARCH_BY_TIME_CONSTRAINT"
    EXPAND_LEXICAL_TERMS = "EXPAND_LEXICAL_TERMS"
    REQUEST_CLARIFICATION = "REQUEST_CLARIFICATION"
    ABSTAIN = "ABSTAIN"


# 2. 核心实体


class SourceLocation(BaseModel):
    """文档中的位置定位"""

    document_id: str
    start: int = 0
    end: int = 0
    section: str | None = None


class KnowledgeBase(BaseModel):
    id: str
    name: str
    created_at: datetime
    active_index_version_id: str | None = None


class Document(BaseModel):
    id: str
    knowledge_base_id: str
    filename: str
    content_sha256: str
    object_path: str
    status: DocumentStatus = DocumentStatus.PENDING
    created_at: datetime


class IndexVersion(BaseModel):
    id: str
    knowledge_base_id: str
    status: IndexStatus
    config: dict[str, Any] = Field(default_factory=dict)
    document_manifest: list[dict[str, Any]] = Field(default_factory=list)
    chunk_count: int = 0
    created_at: datetime
    activated_at: datetime | None = None


class Chunk(BaseModel):
    id: str
    index_version_id: str
    document_id: str
    ordinal: int
    text: str
    contextual_text: str  # 含上下文的增强文本
    source: SourceLocation
    embedding: list[float] = Field(default_factory=list)


class Run(BaseModel):
    id: str
    knowledge_base_id: str
    question: str
    status: str = "running"
    route: Route | None = None
    answer: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class TraceEvent(BaseModel):
    run_id: str
    sequence: int
    stage: str
    payload: dict[str, Any] = {}
    created_at: datetime


# 3. 值对象


class RetrievalHit(BaseModel):
    chunk_id: str
    text: str
    contextual_text: str
    source: SourceLocation
    #: 语义（余弦）相似度，始终为真实值，供证据门控与置信度使用
    dense_score: float
    rank: int
    #: BM25 关键词分数（混合检索开启时有值；纯 Dense 或未命中为 0.0）
    bm25_score: float = 0.0
    #: RRF 融合分（仅用于排序；0.0 表示未参与融合）
    fused_score: float = 0.0
    #: rerank 后的多信号组合分（仅用于排序；0.0 表示未参与重排）
    rerank_score: float = 0.0


class RetrievalResult(BaseModel):
    index_version_id: str | None = None
    hits: list[RetrievalHit] = Field(default_factory=list)
    query: str = ""
    #: True 表示远端嵌入不可用、本次检索临时改用本地确定性向量（质量下降但可用）
    degraded_embedding: bool = False
    #: 本次检索**实际使用**的嵌入后端（来自索引 provenance，可能与当前配置不同）。
    #: 门控阈值必须按它取：配置是语义后端、索引是确定性向量时，用 0.20 会误杀 0.14 的正确证据。
    embedding_backend: str | None = None


class EvidenceSet(BaseModel):
    index_version_id: str | None = None
    selected_chunk_ids: list[str]
    hits: list[RetrievalHit] = Field(default_factory=list)


class EvidenceDecision(BaseModel):
    decision: EvidenceDecisionType
    reason: str
    missing_facts: list[str] = Field(default_factory=list)
    confidence: float = 0.0


class Citation(BaseModel):
    id: str
    chunk_id: str


class Claim(BaseModel):
    text: str = ""
    citation_ids: list[str] = Field(default_factory=list)


class VerificationIssue(BaseModel):
    id: str = Field(default_factory=lambda: new_id("issue_"))
    issue_type: VerificationIssueType
    claim_text: str = ""
    citation_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    reason: str = ""
    severity: str = "error"


class VerificationReport(BaseModel):
    status: VerificationStatus
    claims: list[Claim] = []
    issues: list[VerificationIssue] = []
    verified_citation_ids: list[str] = []
    created_at: datetime


class FailureReport(BaseModel):
    id: str
    run_id: str
    failure_type: FailureType
    root_cause: str
    #: 具体原因（这一次的门控判断 / 校验问题），不是按类型写死的通用文案。
    #: 例如「no evidence for 研发费用 on 第三季度」、"the follow-up asks for 2024 …"
    detail: str | None = None
    evidence_chunk_ids: list[str] = []
    verifier_issue_ids: list[str] = []
    suggested_strategy: str | None = None
    confidence: float
    created_at: datetime


class ReflectionPlan(BaseModel):
    strategy: ReflectionStrategy
    rewritten_queries: list[str] = []
    retrieval_options: dict[str, Any] = {}
    reason: str


# 4. API 契约


class UploadResponse(BaseModel):
    id: str
    filename: str
    status: DocumentStatus


class DocumentRead(Document):
    pass


class RetrieveRequest(BaseModel):
    knowledge_base_id: str
    query: str
    top_k: int | None = None
    index_version_id: str | None = None


class RetrieveResponse(RetrievalResult):
    pass


class QueryRequest(BaseModel):
    knowledge_base_id: str
    question: str


class QueryResponse(BaseModel):
    run_id: str
    answer: str | None = None
    route: Route


class RunDetail(BaseModel):
    run: Run
    traces: list[TraceEvent] = Field(default_factory=list)


# SourceLocation 定义在 Chunk 之后，Python 运行时无法提前解析类型注解 ， 修复前向引用
Chunk.model_rebuild()
