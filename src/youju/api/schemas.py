"""对外契约：显式 Pydantic 模型 → FastAPI 自动生成 OpenAPI 3.1 文档。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CreateKnowledgeBaseRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)


class CreateKnowledgeBaseResponse(BaseModel):
    knowledge_base_id: str
    name: str


class IngestResponse(BaseModel):
    """同步导入：返回时原件与索引都已可用。"""

    document_id: str
    index_version_id: str
    chunk_count: int
    content_sha256: str
    stored_bytes: int = 0
    document_count: int = 1
    mode: Literal["incremental", "rebuild"] = "incremental"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    knowledge_base_id: str = Field(min_length=1)


class QueryResponse(BaseModel):
    status: Literal["success", "clarify", "abstain", "verification_failed", "error"]
    answer: str | None = None
    citations: list[str] = Field(default_factory=list)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    route: Literal["answer", "abstain", "clarify"]
    reason: str | None = None
    failure_type: str | None = None
    run_id: str
    trace_id: str
    usage: dict[str, Any] = Field(default_factory=dict)


class RunDetailResponse(BaseModel):
    run_id: str
    question: str
    route: str
    answer: str | None
    citations: Any
    evidence: Any
    failure_type: str | None
    reason: str | None
    trace_id: str
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    dependencies: dict[str, bool] = Field(default_factory=dict)
