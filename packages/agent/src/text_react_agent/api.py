"""FastAPI 服务层：生命周期、并发上限、SSE 事件流、指标与安全中间件。

解决什么问题
------------
改造前 OpenAI 兼容接口绕过 ``_global_semaphore``、错误响应恒为 HTTP 200、队列丢弃事件
用动态中文当事件名；服务缺 trace_id、鉴权、限流、请求体上限与安全响应头；HTTP 连接池
与 Redis 客户端在应用退出时没有统一回收。

知识点
------
* ``ContextVar`` 协程上下文隔离：每个请求生成独立 trace_id 并写进 ``X-Trace-Id``。
* 依赖注入式鉴权 / 限流：``Depends`` 挂在路由上，``/health`` 免鉴权保持探活可用。
* ``lifespan`` 统一管理资源：MCP 子进程、HTTP 连接池、Redis 客户端在 finally 里回收。
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from pydantic import BaseModel, Field

from text_react_agent import knowledge_backend, security
from text_react_agent.agent import close_http_client, run_agent
from text_react_agent.budget import reset_redis_clients
from text_react_agent.config import (
    CORS_ALLOW_ORIGINS,
    EVENT_QUEUE_PUT_TIMEOUT,
    MAX_CONCURRENT_RUNS,
    MAX_QUEUE_SIZE,
    MAX_SESSION_ID_LENGTH,
    MAX_TASK_LENGTH,
    RAG_MCP_ENABLED,
    SSE_KEEPALIVE_SECONDS,
)
from text_react_agent.config import config as app_config
from text_react_agent.errors import classify_error
from text_react_agent.knowledge_backend import McpKnowledgeBackend
from text_react_agent.logger import (
    bind_trace_id,
    log_event,
    new_trace_id,
    reset_trace_id,
)
from text_react_agent.mcp_client import client_from_config
from text_react_agent.metrics import METRICS
from text_react_agent.runtime import readiness


class TaskRequest(BaseModel):
    task: str = Field(min_length=1, max_length=MAX_TASK_LENGTH)
    session_id: str = Field(min_length=1, max_length=MAX_SESSION_ID_LENGTH)


_global_semaphore = asyncio.Semaphore(MAX_CONCURRENT_RUNS)

#: 业务端点统一挂载的鉴权 / 限流依赖；/health 不挂，保持免鉴权探活。
_AUTH_DEPS = [Depends(security.require_api_key), Depends(security.rate_limit_guard)]

#: 进程启动时刻（存活探针暴露 uptime，便于确认「重启过没有」）
_started_at = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """启动时拉起 RAG MCP 子进程，退出时关闭所有共享资源。

    MCP 启动失败不阻断服务：文件工具仍可用，``/health`` 会报告 error。
    """
    app.state.mcp_status = "disabled"
    client = None
    if RAG_MCP_ENABLED:
        try:
            client = client_from_config(app_config)
            await client.start()
        except Exception as exc:
            client = None
            app.state.mcp_status = f"error: {exc}"
            log_event("rag_mcp_startup_error", "system", error=str(exc))
        else:
            knowledge_backend.set_backend(McpKnowledgeBackend(client))
            app.state.mcp_status = "ready"
    try:
        yield
    finally:
        knowledge_backend.set_backend(None)
        if client is not None:
            await client.close()
        # 知识点：应用退出时统一回收连接池，避免长跑进程泄漏 socket / 文件描述符。
        await close_http_client()
        reset_redis_clients()


#: 单页界面的资源目录（随包分发，见 pyproject 的 package-data）。
_WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="有据 · 可溯源知识库问答", lifespan=lifespan)


@app.middleware("http")
async def _record_metrics(request, call_next):
    """记录每个请求的耗时与状态码；``/metrics`` 自身不计入，避免自噪声。"""
    route = _metric_route(request.url.path)
    if route is None:
        return await call_next(request)
    METRICS.begin()
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        METRICS.finish(route, 500, (time.perf_counter() - started) * 1000, error_kind="unhandled")
        raise
    METRICS.finish(route, response.status_code, (time.perf_counter() - started) * 1000)
    return response


@app.middleware("http")
async def _trace_context(request, call_next):
    """知识点：ContextVar 协程上下文隔离——每请求一个 trace_id，随响应头返回。

    ``call_next`` 在 BaseHTTPMiddleware 里以复制当前 context 的方式启动下游任务，
    因此端点里 ``log_event`` 读到的 trace_id 与响应头一致，且并发请求互不串号。
    """
    trace_id = new_trace_id()
    token = bind_trace_id(trace_id)
    try:
        response = await call_next(request)
    finally:
        reset_trace_id(token)
    response.headers["X-Trace-Id"] = trace_id
    for name, value in security.SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    return response


def _metric_route(path: str) -> str | None:
    """把真实路径归一到指标路由，控制指标基数。"""
    if path == "/metrics":
        return None
    if path in {"/invoke", "/stream", "/health", "/health/live", "/health/ready"}:
        return path
    return "other"


def _note_usage(usage: dict[str, Any]) -> None:
    """把一次 run 的 token 与成本记入进程指标（无用量时不记）。"""
    if not usage or not usage.get("calls"):
        return
    METRICS.note_usage(
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
        usage.get("cost_cny", 0.0),
    )


def _error_kind(status: int, detail: str) -> str:
    """从分类结果里提炼一个稳定的错误种类，便于在 /metrics 里聚合。"""
    text = re.split(r"[（(：:]", detail, maxsplit=1)[0].strip()
    return f"{status}:{text[:24]}" if text else f"{status}:unknown"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> HTMLResponse:
    """单页界面：提问 + 引用展开。页面不携带业务数据，故不挂鉴权。"""
    return HTMLResponse((_WEB_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/ui", include_in_schema=False)
async def ui() -> RedirectResponse:
    """兼容旧入口：``/ui`` 跳到 ``/``。"""
    return RedirectResponse("/", status_code=307)


@app.get("/og.svg", include_in_schema=False)
async def og_image() -> FileResponse:
    """分享卡片图（排版型，无摄影素材）。"""
    return FileResponse(_WEB_DIR / "og.svg", media_type="image/svg+xml")


@app.get("/health")
async def health():
    """兼容入口：保留 ``status`` / ``mcp`` 字段（既有探活脚本与测试依赖）。

    新部署请改用 ``/health/live`` 与 ``/health/ready``：前者只看进程，后者看依赖。
    """
    return {"status": "ok", "mcp": getattr(app.state, "mcp_status", "disabled")}


@app.get("/health/live")
async def health_live():
    """存活探针：只证明事件循环还能响应（不查依赖，避免依赖抖动触发重启风暴）。"""
    return {"status": "alive", "uptime_seconds": round(time.time() - _started_at, 1)}


@app.get("/health/ready")
async def health_ready():
    """就绪探针：工作区可写 + 会话后端可用 + 知识库后端可用；不就绪返回 503。"""
    ok, detail = readiness(app.state, app_config)
    return JSONResponse(status_code=200 if ok else 503, content={"ready": ok, **detail})


@app.get("/metrics", dependencies=_AUTH_DEPS)
async def metrics():
    """运行指标快照（进程内，多 worker 各自独立）。"""
    snapshot = METRICS.snapshot()
    snapshot["config"] = {
        "mcp": getattr(app.state, "mcp_status", "disabled"),
        "session_backend": app_config.session_backend,
        "max_concurrent_runs": MAX_CONCURRENT_RUNS,
        "rag_mcp_enabled": RAG_MCP_ENABLED,
    }
    return snapshot


@app.post(
    "/invoke",
    dependencies=_AUTH_DEPS,
    responses={
        409: {
            "description": "Session busy: the session is currently occupied by another request",
            "content": {"application/json": {"example": {"detail": "session busy"}}},
        },
        500: {
            "description": "Server error: unexpected failure while running the agent",
            "content": {"application/json": {"example": {"detail": "server error"}}},
        },
    },
)
async def invoke(task_request: TaskRequest):
    usage: dict[str, Any] = {}
    try:
        async with _global_semaphore:
            result = await run_agent(task_request.task, task_request.session_id, usage_sink=usage)
        _note_usage(usage)
        return {"session_id": task_request.session_id, "result": result, "usage": usage}
    except Exception as exc:
        status, detail = classify_error(exc)
        METRICS.note_error(_error_kind(status, detail))
        raise HTTPException(status_code=status, detail=detail) from exc


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """格式化 SSE 消息 / Format an SSE message."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _send_final_result(
    agent_task: asyncio.Task, format_sse, usage: dict[str, Any] | None = None
) -> AsyncIterator[str]:
    """发送 Agent 任务的最终结果或错误 / Send the final result or error."""
    try:
        result = agent_task.result()
        payload: dict[str, Any] = {"result": result}
        if usage:
            payload["usage"] = usage
            _note_usage(usage)
        yield format_sse("done", payload)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        status, detail = classify_error(exc)
        METRICS.note_error(_error_kind(status, detail))
        yield format_sse("error", {"status": status, "detail": detail})


async def _event_generator(
    queue: asyncio.Queue,
    agent_task: asyncio.Task,
    format_sse,
    usage: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    """从队列读取事件并转换为 SSE / Read queued events and format SSE output."""
    try:
        async for sse in _sse_event_generator(agent_task, format_sse, queue):
            yield sse

        while not queue.empty():
            event, data = queue.get_nowait()
            yield format_sse(event, data)

        async for sse in _send_final_result(agent_task, format_sse, usage):
            yield sse

    except asyncio.CancelledError:
        if not agent_task.done():
            agent_task.cancel()
            await asyncio.gather(agent_task, return_exceptions=True)
        raise
    finally:
        if not agent_task.done():
            agent_task.cancel()
            await asyncio.gather(agent_task, return_exceptions=True)


async def _sse_event_generator(agent_task: asyncio.Task, format_sse, queue: asyncio.Queue):
    while True:
        if agent_task.done() and queue.empty():
            break

        try:
            event, data = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_SECONDS)
            yield format_sse(event, data)
        except TimeoutError:
            if agent_task.done() and queue.empty():
                break
            yield ": keep-alive\n\n"


@app.post("/stream", dependencies=_AUTH_DEPS)
async def stream(task_request: TaskRequest):
    """流式返回 ReAct Agent 事件 / Stream ReAct Agent events as SSE."""
    queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)

    async def emit(event: str, data: dict[str, Any]) -> None:
        try:
            await asyncio.wait_for(queue.put((event, data)), timeout=EVENT_QUEUE_PUT_TIMEOUT)
        except TimeoutError:
            # 知识点：稳定事件名 + 字段，动态中文事件名会让指标基数随输入膨胀、无法聚合。
            log_event(
                "event_queue_full",
                task_request.session_id,
                level="WARN",
                dropped_event=event,
                queue_size=MAX_QUEUE_SIZE,
            )

    usage: dict[str, Any] = {}

    async def run_limited():
        """在全局信号量限制下运行 Agent。"""
        async with _global_semaphore:
            return await run_agent(
                task_request.task,
                task_request.session_id,
                on_event=emit,
                usage_sink=usage,
            )

    agent_task = asyncio.create_task(run_limited())

    return StreamingResponse(
        _event_generator(queue, agent_task, _format_sse, usage),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no-cache",
        },
    )


# ---------------------------------------------------------------- 中间件注册
# add_middleware 插到用户栈最外层；放在所有路由/装饰器之后注册，保证顺序明确。
# 纯 ASGI 的 BodySizeLimitMiddleware 同时负责安全响应头与 413，CORS 只在白名单非空时挂载。


def _install_middleware() -> None:
    options = security.cors_kwargs(CORS_ALLOW_ORIGINS)
    if options:
        app.add_middleware(CORSMiddleware, **options)
    app.add_middleware(security.BodySizeLimitMiddleware)


_install_middleware()
