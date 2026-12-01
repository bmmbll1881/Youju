"""应用装配：生命周期、trace 中间件、CORS、OpenAPI 路由。

接入层无状态，可多副本；状态全部在 PG（含原始文件）/ Redis。
生产启动配置不合格直接抛错（fail-fast），本地 dev 只打警告，方便先起容器再联调。
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from youju import __version__
from youju.adapters.models import build_models
from youju.adapters.parsers import build_parser
from youju.adapters.postgres import PostgresStore
from youju.adapters.redis_cache import RedisCache
from youju.api.routes import health_router, router
from youju.config import get_settings, production_problems
from youju.domain.pipeline import Dependencies
from youju.observability import REQUESTS, configure, instrument_app, log

settings = get_settings()
configure(settings)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    problems = production_problems(settings)
    if settings.is_production and problems:
        raise RuntimeError("生产配置校验失败：\n- " + "\n- ".join(problems))
    if problems:
        log.warning("production_config_advisory", problems=problems)

    store = PostgresStore(settings)
    models = build_models(settings)
    cache = RedisCache(settings)
    parser = build_parser(settings)
    app.state.dependencies = Dependencies(
        settings=settings,
        store=store,
        models=models,
        cache=cache,
        parser=parser,
    )

    if settings.bootstrap_api_key:
        try:
            await store.bootstrap("default", settings.bootstrap_api_key.get_secret_value())
        except Exception as error:  # noqa: BLE001
            if settings.is_production:
                raise
            log.warning("bootstrap_skipped_dev", error=str(error))

    instrument_app(app)
    log.info("service_started", environment=settings.environment, version=__version__)
    try:
        yield
    finally:
        await models.aclose()
        await cache.aclose()
        await store.aclose()
        closer: Any = getattr(parser, "aclose", None)
        if closer is not None:
            await closer()


app = FastAPI(
    title="有据 Youju · 可溯源知识库问答",
    version=__version__,
    description="答案每条断言带引用；数字可重算；证据不足明确拒答。",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


@app.middleware("http")
async def trace_middleware(request: Request, call_next: Any) -> Any:
    trace_id = request.headers.get("X-Trace-Id") or uuid.uuid4().hex
    structlog.contextvars.bind_contextvars(trace_id=trace_id)
    request.state.trace_id = trace_id
    response = await call_next(request)
    response.headers["X-Trace-Id"] = trace_id
    route = getattr(request.scope.get("route"), "path", None) or "unmatched"
    REQUESTS.labels(route=route, status=str(response.status_code)).inc()
    return response


app.include_router(router)
app.include_router(health_router)
