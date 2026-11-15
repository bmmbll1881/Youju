"""HTTP 路由：OpenAPI 契约 + 健康检查 + Prometheus 指标。"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.responses import Response

from youju.api.deps import DepsDep, TenantDep
from youju.api.schemas import (
    CreateKnowledgeBaseRequest,
    CreateKnowledgeBaseResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RunDetailResponse,
)
from youju.domain.pipeline import IngestionPipeline, QAPipeline, RateLimited
from youju.observability import prometheus_payload
from youju.ports import UpstreamError

router = APIRouter(prefix="/v1")
health_router = APIRouter()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool, list, dict)):
        return value
    return str(value)


@router.post(
    "/knowledge-bases",
    response_model=CreateKnowledgeBaseResponse,
    status_code=status.HTTP_201_CREATED,
    summary="创建知识库",
)
async def create_knowledge_base(
    payload: CreateKnowledgeBaseRequest, tenant: TenantDep, deps: DepsDep
) -> CreateKnowledgeBaseResponse:
    kb_id = await deps.store.create_knowledge_base(tenant, payload.name)
    await deps.store.audit(tenant, tenant.key_label, "create_kb", kb_id, tenant.trace_id)
    return CreateKnowledgeBaseResponse(knowledge_base_id=kb_id, name=payload.name)


@router.post(
    "/knowledge-bases/{kb_id}/documents",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    summary="导入文档并同步增量更新索引",
)
async def ingest_document(
    kb_id: str,
    tenant: TenantDep,
    deps: DepsDep,
    file: UploadFile = File(...),
) -> IngestResponse:
    content = await file.read()
    if len(content) > deps.settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="文件超过上传上限")
    try:
        result = await IngestionPipeline(deps).ingest(
            tenant, kb_id, file.filename or "document", content
        )
    except UpstreamError as error:
        # 上游失败不是用户输入问题：返回 503，明确告知「旧版本仍在服务」
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return IngestResponse(**result)


@router.post("/query", response_model=QueryResponse, summary="可溯源问答")
async def query(payload: QueryRequest, tenant: TenantDep, deps: DepsDep) -> QueryResponse:
    try:
        result = await QAPipeline(deps).answer(
            tenant,
            payload.question,
            payload.knowledge_base_id,
            trace_id=tenant.trace_id,
        )
    except RateLimited as error:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(error),
            headers={"Retry-After": "60"},
        ) from error
    return QueryResponse(
        status=result.status,
        answer=result.answer,
        citations=list(result.citations),
        evidence=[item.to_dict() for item in result.evidence],
        route=result.route,
        reason=result.reason,
        failure_type=result.failure_type,
        run_id=result.run_id,
        trace_id=result.trace_id,
        usage=result.usage,
    )


@router.get(
    "/documents/{document_id}/content",
    summary="回取原始文件（可溯源：从引用翻回原件）",
    responses={200: {"content": {"application/octet-stream": {}}}},
)
async def get_document_content(document_id: str, tenant: TenantDep, deps: DepsDep) -> Response:
    document = await deps.store.get_document(tenant, document_id)
    if document is None:
        # 越权与不存在同样 404：RLS 让别的租户查不到这条记录
        raise HTTPException(status_code=404, detail="文档不存在")
    digest = str(document["content_sha256"])
    try:
        content = await deps.store.get_document_bytes(tenant, digest)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="原件不存在") from error
    filename = quote(str(document["filename"]))
    return Response(
        content=content,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename}",
            "X-Content-Sha256": digest,
            "X-Content-Length": str(len(content)),
        },
    )


@router.get("/runs/{run_id}", response_model=RunDetailResponse, summary="回查一次问答的完整记录")
async def get_run(run_id: str, tenant: TenantDep, deps: DepsDep) -> RunDetailResponse:
    row = await deps.store.get_run(tenant, run_id)
    if row is None:
        # 越权与不存在返回同一个 404，不泄露资源存在性
        raise HTTPException(status_code=404, detail="运行记录不存在")
    return RunDetailResponse(
        run_id=str(row["id"]),
        question=str(row["question"]),
        route=str(row["route"]),
        answer=row["answer"],
        citations=_jsonable(row["citations_json"]),
        evidence=_jsonable(row["evidence_json"]),
        failure_type=row["failure_type"],
        reason=row["reason"],
        trace_id=str(row["trace_id"]),
        latency_ms=int(row["latency_ms"] or 0),
    )


@health_router.get("/health/live", response_model=HealthResponse, summary="存活探针（不查依赖）")
async def liveness() -> HealthResponse:
    return HealthResponse(status="alive")


@health_router.get("/health/ready", response_model=HealthResponse, summary="就绪探针（查依赖）")
async def readiness(request: Request) -> HealthResponse:
    deps: Any = request.app.state.dependencies
    # 原始文件与元数据同在 PG，PG 连通即覆盖；不再有独立对象存储要探活。
    checks = {
        "postgres": await _safe_ping(deps.store.ping),
        "redis": await _safe_ping(deps.cache.ping),
    }
    ok = all(checks.values())
    if not ok:
        raise HTTPException(status_code=503, detail="依赖未就绪")
    return HealthResponse(status="ready", dependencies=checks)


async def _safe_ping(callable_: Any) -> bool:
    try:
        return bool(await callable_())
    except Exception:
        return False


@health_router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    payload, content_type = prometheus_payload()
    return Response(content=payload, media_type=content_type)
