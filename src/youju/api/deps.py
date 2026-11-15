"""请求级依赖：租户解析、配额上下文、依赖注入。

鉴权只做一件事：把 API Key 换成 tenant_id；所有业务表由 PostgreSQL RLS 二次兜底，
因此即使某个查询忘了带租户条件，也读不到别人的数据。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from youju.domain.pipeline import Dependencies
from youju.ports import TenantContext


def get_dependencies(request: Request) -> Dependencies:
    deps: Dependencies = request.app.state.dependencies
    return deps


def _trace_id(request: Request) -> str:
    return str(getattr(request.state, "trace_id", ""))


async def get_tenant(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> TenantContext:
    raw = x_api_key
    if not raw and authorization and authorization.lower().startswith("bearer "):
        raw = authorization[7:].strip()
    if not raw:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="缺少 API Key")

    deps = get_dependencies(request)
    context = await deps.store.resolve_api_key(raw)
    if context is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="API Key 无效或已吊销")
    return TenantContext(
        tenant_id=context.tenant_id,
        key_label=context.key_label,
        trace_id=_trace_id(request),
    )


TenantDep = Annotated[TenantContext, Depends(get_tenant)]
DepsDep = Annotated[Dependencies, Depends(get_dependencies)]
