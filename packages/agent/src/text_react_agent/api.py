import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from text_react_agent import knowledge_backend, openai_compat
from text_react_agent.agent import run_agent
from text_react_agent.config import (
    EVENT_QUEUE_PUT_TIMEOUT,
    MAX_CONCURRENT_RUNS,
    MAX_QUEUE_SIZE,
    MAX_SESSION_ID_LENGTH,
    MAX_TASK_LENGTH,
    RAG_MCP_ENABLED,
    SSE_KEEPALIVE_SECONDS,
)
from text_react_agent.config import (
    config as app_config,
)
from text_react_agent.errors import classify_error
from text_react_agent.knowledge_backend import McpKnowledgeBackend
from text_react_agent.logger import log_event
from text_react_agent.mcp_client import client_from_config
from text_react_agent.metrics import METRICS


class TaskRequest(BaseModel):
    task: str = Field(min_length=1, max_length=MAX_TASK_LENGTH)
    session_id: str = Field(min_length=1, max_length=MAX_SESSION_ID_LENGTH)


_global_semaphore = asyncio.Semaphore(MAX_CONCURRENT_RUNS)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """启动时拉起 RAG MCP 子进程，退出时关闭。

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


app = FastAPI(title="可溯源知识库问答 · 问答服务", lifespan=lifespan)
# OpenAI 兼容接口（/v1/models、/v1/chat/completions）与内置 Web UI（/ui）
app.include_router(openai_compat.router)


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


def _metric_route(path: str) -> str | None:
    """把真实路径归一到指标路由，控制指标基数。"""
    if path == "/metrics":
        return None
    if path.startswith("/v1/"):
        return "/v1/*"
    if path in {"/invoke", "/stream", "/health", "/ui"}:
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
    """从分类结果里提炼一个稳定的错误种类，便于在 /metrics 里聚合。

    括号里的内容（HTTP 401/403、具体 URL、超时数值）都是动态的，留着会让指标基数
    随输入膨胀，所以统一剥掉。
    """
    text = re.split(r"[（(：:]", detail, maxsplit=1)[0].strip()
    return f"{status}:{text[:24]}" if text else f"{status}:unknown"


@app.get("/health")
async def health():
    """存活与 MCP 依赖状态；``mcp`` 取值 ready / disabled / error: ...。"""
    return {"status": "ok", "mcp": getattr(app.state, "mcp_status", "disabled")}


@app.get("/metrics")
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
    # usage 用「就地填充」传回：run_agent 的返回类型保持不变，调用方与测试都不受影响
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
        # 任务被取消，直接抛出让上层处理 / Propagate cancellation to the caller
        raise
    except Exception as exc:
        # 捕获普通异常（如 MaxStepsExceeded 等），并给出可操作的分类提示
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

        # 清空队列中剩余的所有事件 / Drain remaining queued events
        while not queue.empty():
            event, data = queue.get_nowait()
            yield format_sse(event, data)

        # 发送最终结果（成功或错误） / Send the final result or error
        async for sse in _send_final_result(agent_task, format_sse, usage):
            yield sse

    except asyncio.CancelledError:
        # 客户端断开连接，取消 Agent 任务并等待清理 / Cancel the agent after client disconnect
        if not agent_task.done():
            agent_task.cancel()
            await asyncio.gather(agent_task, return_exceptions=True)
        raise
    finally:
        # 确保 Agent 任务被清理 / Always clean up the agent task
        if not agent_task.done():
            agent_task.cancel()
            await asyncio.gather(agent_task, return_exceptions=True)


async def _sse_event_generator(agent_task: asyncio.Task, format_sse, queue: asyncio.Queue):
    while True:
        # 如果 Agent 任务已完成且队列为空，结束循环 / Stop when task and queue are complete
        if agent_task.done() and queue.empty():
            break

        try:
            # 等待新事件，15 秒超时用于发送 keep-alive / Wait for events and emit keep-alives
            event, data = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_SECONDS)
            yield format_sse(event, data)
        except TimeoutError:
            # 超时未获取到事件，检查是否需要退出 / Check completion after timeout
            if agent_task.done() and queue.empty():
                break
            # 发送 keep-alive 注释 / Send an SSE keep-alive comment
            yield ": keep-alive\n\n"


@app.post("/stream")
async def stream(task_request: TaskRequest):
    """流式返回 ReAct Agent 事件 / Stream ReAct Agent events as SSE."""
    queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)

    async def emit(event: str, data: dict[str, Any]) -> None:
        try:
            # 优先等待队列腾出空间，超时后降级丢弃 / Wait for queue space, then drop on timeout
            await asyncio.wait_for(queue.put((event, data)), timeout=EVENT_QUEUE_PUT_TIMEOUT)
        except TimeoutError:
            log_event(f"事件队列已满，丢弃事件: {event}", task_request.session_id)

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
