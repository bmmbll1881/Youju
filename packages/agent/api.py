import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import knowledge_backend
from agent import MaxStepsExceeded, SessionBusyError, run_agent
from budget import BudgetExceeded
from config import (
    EVENT_QUEUE_PUT_TIMEOUT,
    MAX_CONCURRENT_RUNS,
    MAX_QUEUE_SIZE,
    MAX_SESSION_ID_LENGTH,
    MAX_TASK_LENGTH,
    RAG_MCP_ENABLED,
    SSE_KEEPALIVE_SECONDS,
)
from config import (
    config as app_config,
)
from knowledge_backend import McpKnowledgeBackend
from logger import log_event
from mcp_client import McpStartupError, McpToolError, client_from_config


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


app = FastAPI(title="Text ReAct Agent", lifespan=lifespan)


@app.get("/health")
async def health():
    """存活与 MCP 依赖状态；``mcp`` 取值 ready / disabled / error: ...。"""
    return {"status": "ok", "mcp": getattr(app.state, "mcp_status", "disabled")}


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
    try:
        async with _global_semaphore:
            result = await run_agent(task_request.task, task_request.session_id)
        return {"session_id": task_request.session_id, "result": result}
    except Exception as exc:
        status, detail = _classify_error(exc)
        raise HTTPException(status_code=status, detail=detail) from exc


def _classify_error(exc: BaseException) -> tuple[int, str]:
    """把内部异常映射为 ``(HTTP 状态码, 可操作的用户提示)``。

    个人使用场景下 "500 server error" 完全无法自助排障，因此这里把常见失败
    （配置缺失、鉴权、限流、网络、超时、预算、知识库不可用）翻译成明确原因 + 修复建议。
    未知异常仍返回 500，但会带上原始消息，避免信息全部丢失。
    """
    if isinstance(exc, SessionBusyError):
        return 409, "session busy：该会话正被另一个请求占用，请稍后重试或换一个 session_id"
    if isinstance(exc, BudgetExceeded):
        return 429, f"步骤预算已用尽（{exc}）。可调大 .env 的 MAX_STEPS，或把任务拆得更具体"
    if isinstance(exc, MaxStepsExceeded):
        return 400, f"{exc}。可调大 .env 的 MAX_STEPS，或简化任务后重试"
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (401, 403):
            return (
                502,
                f"LLM 鉴权失败（HTTP {status}）：DEEPSEEK_API_KEY 无效或无权限，请更新仓库根 .env 后重启",
            )
        if status == 429:
            return 429, "LLM 限流或额度不足（HTTP 429）：请稍后重试，或检查账户余额"
        return 502, f"LLM 服务返回错误（HTTP {status}）：{exc}"
    if isinstance(exc, httpx.ConnectError):
        return 503, "无法连接 LLM 服务：请检查网络，或确认 .env 的 CHAT_URL 是否正确"
    if isinstance(exc, (httpx.ReadTimeout, httpx.TimeoutException, TimeoutError)):
        return 504, "LLM 调用超时：可调大 .env 的 LLM_TIMEOUT，或稍后重试"
    if isinstance(exc, (McpStartupError, McpToolError)):
        return 503, f"RAG 知识库不可用：{exc}。可运行 `react-agent doctor --full` 排查"

    message = str(exc)
    if "DEEPSEEK_API_KEY" in message:
        return 500, "未配置 DEEPSEEK_API_KEY：请在仓库根 .env 中填写后重启服务"
    if "CHAT_URL" in message:
        return 500, "未配置 CHAT_URL：请在仓库根 .env 中填写 LLM 端点后重启服务"
    if "格式错误" in message:
        return 502, f"上游 LLM 返回内容格式异常：{message}"
    return 500, f"服务内部错误：{message}"


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """格式化 SSE 消息 / Format an SSE message."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _send_final_result(agent_task: asyncio.Task, format_sse) -> AsyncIterator[str]:
    """发送 Agent 任务的最终结果或错误 / Send the final result or error."""
    try:
        result = agent_task.result()
        yield format_sse("done", {"result": result})
    except asyncio.CancelledError:
        # 任务被取消，直接抛出让上层处理 / Propagate cancellation to the caller
        raise
    except Exception as exc:
        # 捕获普通异常（如 MaxStepsExceeded 等），并给出可操作的分类提示
        status, detail = _classify_error(exc)
        yield format_sse("error", {"status": status, "detail": detail})


async def _event_generator(
    queue: asyncio.Queue,
    agent_task: asyncio.Task,
    format_sse,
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
        async for sse in _send_final_result(agent_task, format_sse):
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

    async def run_limited():
        """在全局信号量限制下运行 Agent。"""
        async with _global_semaphore:
            return await run_agent(
                task_request.task,
                task_request.session_id,
                on_event=emit,
            )

    agent_task = asyncio.create_task(run_limited())

    return StreamingResponse(
        _event_generator(queue, agent_task, _format_sse),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no-cache",
        },
    )
