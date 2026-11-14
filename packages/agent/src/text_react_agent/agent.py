"""ReAct Agent 的运行入口：主循环、LLM 调用、历史管理、工具执行与用量计量。

解决什么问题
------------
改造前存在几处「看起来能跑、上生产会出事」的问题：模块级 httpx 单例无锁且永不关闭；
LLM 调用失败后无限 ``continue`` 直到跑完 ``max_steps`` 次付费调用；``BudgetExceeded`` /
``SessionBusyError`` 被就地转换成别的异常，导致 429 / 409 错误码永远不可达；
``asyncio.to_thread`` 加锁期间被取消会泄漏会话锁；模型名、端点、密钥散落读取 env。

为什么这样设计
--------------
* **知识点：异常分层与错误码**。异常统一定义在 ``errors.py``，这里只做 re-export，
  保证 ``classify_error`` 能按 ``isinstance`` 给出正确状态码。
* **知识点：双重检查锁**。``get_http_client`` 用 ``threading.Lock`` 保护单例创建，
  ``close_http_client`` 交给应用 lifespan 统一回收连接池。
* **知识点：asyncio.shield 取消语义**。``to_thread`` 被取消时线程仍会跑完，必须把
  「加锁」包成不可取消的原子段，并在释放前等它收尾，否则会留下永久占用的会话锁。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

import httpx
from pydantic import BaseModel
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

if TYPE_CHECKING:  # 仅类型引用：避免把记忆模块的 sqlite 依赖带进导入期。
    from text_react_agent.memory import LongTermMemory

from text_react_agent import config as config_module
from text_react_agent.budget import StepBudget
from text_react_agent.config import (
    CHAT_URL,
    CONTEXT_KEEP_RECENT_MESSAGES,
    CONTEXT_TOKEN_LIMIT,
    EMIT_THOUGHT,
    LLM_MAX_RETRIES,
    LLM_MODEL,
    LLM_TIMEOUT,
    MAX_STEPS,
    RAG_MCP_TOOL_TIMEOUT,
    TOOL_TIMEOUT,
)
from text_react_agent.context import compress_conversation, should_compress
from text_react_agent.errors import (
    ConfigurationError,
    LlmRetriesExhausted,
    MaxStepsExceeded,
    UpstreamResponseError,
)
from text_react_agent.logger import log_event
from text_react_agent.metrics import METRICS
from text_react_agent.parser import parse_response
from text_react_agent.prompts import build_system_prompt
from text_react_agent.tool_dispatch import constraint_for, execute_tool_async, format_observation
from text_react_agent.tools import LOCAL_TOOL_REGISTRY, TOOL_REGISTRY
from text_react_agent.usage import UsageMeter, meter_run, record_usage

# 知识点：re-export 别名。异常类统一在 errors.py 定义，保留旧 import 路径，
# 同时避免 errors.py 反向 import 本模块造成循环依赖。
__all__ = ["MaxStepsExceeded", "call_llm", "close_http_client", "get_http_client", "run_agent"]

EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]
LLMCallable = Callable[[list[dict[str, str]], str | None, str, int | None], Awaitable[str]]
# 工具执行函数：同步函数会被放进线程池，协程函数会被直接 await
# 工具执行器既可能是同步函数也可能是协程函数，返回值还可能是 str / dict；
# _run_tool 统一兼容三种形态并把结果交给 format_observation 收缩，因此这里用 Any
# 表示「形状由执行器决定」，比强行写成 Callable[..., str | Awaitable[str]] 更诚实。
ToolExecutor = Callable[[str, Any], Any]


# 模块级异步 HTTP 客户端，随应用生命周期复用连接池。
_client: httpx.AsyncClient | None = None
_client_lock = threading.Lock()


def get_http_client() -> httpx.AsyncClient:
    """返回共享的 ``httpx.AsyncClient``（知识点：双重检查锁，避免并发重复建池）。"""
    global _client
    if _client is None or _client.is_closed:
        with _client_lock:
            if _client is None or _client.is_closed:
                _client = httpx.AsyncClient(timeout=httpx.Timeout(LLM_TIMEOUT))
    return _client


async def close_http_client() -> None:
    """关闭共享客户端；由 FastAPI lifespan 的 finally 调用，避免连接池泄漏。"""
    global _client
    with _client_lock:
        client, _client = _client, None
    if client is not None and not client.is_closed:
        await client.aclose()


async def _request_llm(
    client, url: str, headers: dict[str, str], data: dict[str, Any]
) -> httpx.Response:
    response = await client.post(url, headers=headers, json=data)
    response.raise_for_status()
    return response


def _is_retryable_status(status: int) -> bool:
    return status == 429 or 500 <= status < 600


def _build_full_messages(messages: list[dict], skill_prompt: str | None) -> list[dict]:
    """构建完整的消息列表，包含系统提示"""
    system_prompt = build_system_prompt()
    full_system_prompt = f"{skill_prompt}\n{system_prompt}" if skill_prompt else system_prompt
    full_messages = [{"role": "system", "content": full_system_prompt}]
    full_messages.extend(messages)
    return full_messages


def _extract_content(response: httpx.Response, session_id: str, step: int | None) -> str:
    """从 LLM 响应中提取内容，并记录 token 使用（如果存在）。

    格式异常抛 ``UpstreamResponseError``（带稳定错误码），不再用字符串匹配分类。
    """
    try:
        payload = response.json()
    except json.JSONDecodeError as error:
        raise UpstreamResponseError("DeepSeek 返回内容格式错误") from error

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise UpstreamResponseError("DeepSeek 返回内容格式错误") from error

    usage = payload.get("usage")
    if usage:
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        record_usage(prompt_tokens, completion_tokens)
        log_event(
            "llm_token_usage",
            session_id,
            step,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    return content


async def call_llm(
    messages: list[dict],
    skill_prompt: str | None = None,
    session_id: str = "",
    step: int | None = None,
) -> str:
    """异步调用 LLM，带重试与超时；配置缺失时抛 ``ConfigurationError``。

    Args:
        messages: 对话消息（不含 system 角色）
        skill_prompt: 可选的技能提示，将拼接到全局 SYSTEM_PROMPT 前面
        session_id: 会话ID，用于记录日志和重试
        step: 步骤ID，用于记录日志和重试
    """
    # 知识点：配置收敛 + 延迟校验。env 读取统一走 config.runtime_env，
    # 缺失 LLM 端点/凭据时在这里（真正发起请求前）才失败，而不是导入期。
    api_key = config_module.runtime_env("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise ConfigurationError("未配置 DEEPSEEK_API_KEY")

    url = config_module.runtime_env("CHAT_URL", CHAT_URL)
    if not url:
        raise ConfigurationError("未配置 CHAT_URL")

    full_messages = _build_full_messages(messages, skill_prompt)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    data = {
        # LLM_MODEL 不再是「只在回显里用」的死配置。
        "model": config_module.runtime_env("LLM_MODEL", LLM_MODEL),
        "messages": full_messages,
        "temperature": 0.0,
    }

    client = get_http_client()
    return await _call_with_retry(client, url, headers, data, session_id=session_id, step=step)


def _is_retryable_error(exc: BaseException) -> bool:
    """哪些异常值得重试：网络抖动与 429/5xx 值得，4xx 参数错误不值得。

    知识点：**只重试可恢复错误**。把 400/401/403 也重试，只会把「配置错了」
    变成「跑得很慢才报错」，并放大付费调用。
    """
    if isinstance(exc, (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return _is_retryable_status(exc.response.status_code)
    return False


def _log_retry(session_id: str, step: int | None):
    """构造 tenacity 的 ``before_sleep`` 回调：每次真正等待前记一条结构化日志。"""

    def _hook(retry_state: Any) -> None:
        error = retry_state.outcome.exception() if retry_state.outcome else None
        next_action = retry_state.next_action
        log_event(
            "llm_retry",
            session_id,
            step,
            # 只记异常类型：原始文本可能含 URL / 密钥。
            reason=type(error).__name__ if error else "unknown",
            wait=round(getattr(next_action, "sleep", 0.0), 3),
            attempt=retry_state.attempt_number,
        )

    return _hook


async def _call_with_retry(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    data: dict[str, Any],
    *,
    session_id: str = "",
    step: int | None = None,
) -> str:
    """带指数退避的调用。重试策略交给 ``tenacity``（项目已声明依赖）。

    替换自研的重试循环：退避序列（2s/4s/8s）、最大尝试次数、异常筛选、重试日志
    原先散在 ``for attempt in range(...)`` + ``_retry()`` 里，``_retry`` 还要自己判
    「是不是最后一次」；改由 ``stop_after_attempt`` / ``wait_exponential`` /
    ``retry_if_exception`` 声明，语义更直白，也少了「最后一次把原异常 raise 出去」的
    手工约定。``reraise=True`` 保证耗尽后抛出的是**原始异常**（而非 RetryError），
    与改造前一致，上层错误分类不受影响。

    ``wait_exponential(multiplier=2, exp_base=2)`` 产出 2、4、8……，与原先的
    ``2 ** attempt`` 逐项相同。
    """
    max_attempts = max(1, LLM_MAX_RETRIES + 1)
    retrying = AsyncRetrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=2, exp_base=2),
        retry=retry_if_exception(_is_retryable_error),
        before_sleep=_log_retry(session_id, step),
        reraise=True,
    )
    async for attempt in retrying:
        with attempt:
            response = await _request_llm(client, url, headers, data)
            return _extract_content(response, session_id, step)
    # 理论不可达：循环要么 return，要么在最后一次尝试上抛异常。
    raise LlmRetriesExhausted("LLM 调用重试次数耗尽")


class HistoryManager:
    """管理对话历史的追加、压缩和持久化。"""

    def __init__(
        self,
        budget: StepBudget,
        task: str,
        emit: EventCallback,
        llm_call: LLMCallable = call_llm,
        session_id: str = "",
    ):
        self.budget = budget
        self.task = task
        self.emit = emit
        self.llm_call = llm_call
        self.session_id = session_id
        self.current_step: int | None = None
        self._last_compressed_len: int | None = None

    async def load(self) -> list[dict]:
        """异步加载会话历史；加载失败时降级为新的历史。"""
        try:
            history = await asyncio.to_thread(self.budget.load_history)
        except Exception as error:
            await self.emit("history_load_error", {"error": str(error)})
            return [
                {"role": "system", "content": build_system_prompt()},
                {"role": "user", "content": self.task},
            ]

        if not history:
            return [
                {"role": "system", "content": build_system_prompt()},
                {"role": "user", "content": self.task},
            ]
        if not any(m.get("role") == "system" for m in history):
            history.insert(0, {"role": "system", "content": build_system_prompt()})

        history.append({"role": "user", "content": self.task})
        return await self.save(history)

    async def append_and_save(
        self,
        history: list[dict],
        role: str,
        content: str,
    ) -> list[dict]:
        """追加一条消息，自动压缩并保存，返回更新后的历史。"""
        history.append({"role": role, "content": content})
        return await self.save(history)

    async def append_many_and_save(
        self,
        history: list[dict],
        messages: list[dict],
    ) -> list[dict]:
        """追加多条消息，自动压缩并保存，返回更新后的历史。"""
        history.extend(messages)
        return await self.save(history)

    async def save(self, history: list[dict]) -> list[dict]:
        """保存历史前自动检查并压缩。"""
        history = await self._compress_if_needed(history)
        await asyncio.to_thread(self.budget.save_history, history)
        return history

    async def _compress_if_needed(self, history: list[dict]) -> list[dict]:
        """如果需要压缩则压缩，并发出事件（带节流，避免重复付费摘要）。"""
        if not should_compress(history, CONTEXT_TOKEN_LIMIT):
            return history
        if self._last_compressed_len is not None and len(history) <= self._last_compressed_len + 1:
            return history
        old_cnt = len(history)
        try:
            history = await compress_conversation(
                history,
                self.llm_call,
                system_msg=build_system_prompt(),
                keep_recent=CONTEXT_KEEP_RECENT_MESSAGES,
                session_id=self.session_id,
                step=self.current_step,
            )
            new_cnt = len(history)
            if new_cnt < old_cnt:
                self._last_compressed_len = new_cnt
            await self.emit("context_compressed", {"before": old_cnt, "after": new_cnt})
        except Exception as error:
            await self.emit("context_compression_error", {"error": str(error)})
        return history


def _validate_max_steps(max_steps: int | None) -> int:
    """解析并校验最大步数，返回实际使用的步数上限。"""
    steps = MAX_STEPS if max_steps is None else max_steps
    if steps < 1:
        raise ValueError("max_steps 至少应为 1")
    return steps


def _resolve_max_steps(max_steps: int | None, budget: StepBudget | None) -> int:
    """解析最终步数上限，已有 budget 优先。"""
    if budget is not None:
        return _validate_max_steps(budget.max_steps)
    return _validate_max_steps(max_steps)


def _consume_step(budget: StepBudget) -> None:
    """消耗一步预算。

    知识点：异常透传。改造前这里把 ``BudgetExceeded`` 转成 ``MaxStepsExceeded``，
    使 429 分支永不触发；现在原样抛出，``errors.classify_error`` 才能给出正确的 429。
    """
    budget.consume()


def _validate_tool_input(model_cls: BaseModel, tool_input: Any) -> Any:
    """把 action_input 解析并校验为工具入参模型实例。"""
    if isinstance(tool_input, str):
        return model_cls.model_validate_json(tool_input)
    return model_cls.model_validate(tool_input)


def _tool_timeout(tool_name: str) -> float:
    """按工具返回超时秒数：本地文件 IO 用 TOOL_TIMEOUT，MCP 用独立超时。"""
    if tool_name in LOCAL_TOOL_REGISTRY:
        return TOOL_TIMEOUT
    return RAG_MCP_TOOL_TIMEOUT


async def _run_tool(
    tool_executor: ToolExecutor,
    tool_name: str,
    validated_input: Any,
    timeout: float,
) -> Any:
    """调用工具执行器，兼容同步与异步两种实现。"""
    if inspect.iscoroutinefunction(tool_executor):
        return await asyncio.wait_for(tool_executor(tool_name, validated_input), timeout)

    result = await asyncio.wait_for(
        asyncio.to_thread(tool_executor, tool_name, validated_input), timeout
    )
    if inspect.isawaitable(result):
        result = await asyncio.wait_for(result, timeout)
    return result


async def _execute_action(
    tool_result: Any,
    tool_executor: ToolExecutor,
    emit: EventCallback,
) -> str:
    """执行 LLM 输出中解析出的动作，返回 observation 文本。"""
    started_at = time.perf_counter()
    if not tool_result.action:
        observation = "未能解析出有效动作，请按格式重新输出。"
        await emit("parse_error", {"error": observation})
        return observation

    tool_name, tool_input = tool_result.action, tool_result.action_input
    tool_meta = TOOL_REGISTRY.get(tool_name)
    if not tool_meta:
        observation = f"工具不存在: 工具 {tool_name} 不存在"
        await emit("tool_error", {"error": observation, "duration_ms": _elapsed_ms(started_at)})
        return observation

    try:
        validated_input = _validate_tool_input(tool_meta["model"], tool_input)
    except Exception as error:
        observation = f"输入验证错误: {error!s}"
        await emit("tool_error", {"error": observation, "duration_ms": _elapsed_ms(started_at)})
        return observation

    try:
        raw_output = await _run_tool(
            tool_executor, tool_name, validated_input, _tool_timeout(tool_name)
        )
    except TimeoutError:
        observation = f"工具调用超时: 工具 {tool_name} 超时"
        await emit("tool_error", {"error": observation, "duration_ms": _elapsed_ms(started_at)})
        return observation
    except Exception as error:
        observation = f"工具调用错误: {error!s}"
        await emit("tool_error", {"error": observation, "duration_ms": _elapsed_ms(started_at)})
        return observation

    observation = format_observation(raw_output)
    constraint = constraint_for(raw_output)
    if constraint:
        observation = f"{observation}\n\n{constraint}"
    await emit("tool_call", {"tool_name": tool_name, "tool_input": tool_input})
    await emit("tool_output", {"output": observation, "duration_ms": _elapsed_ms(started_at)})
    if isinstance(raw_output, dict) and "status" in raw_output:
        METRICS.note_knowledge(
            status=str(raw_output.get("status") or ""),
            failure_type=raw_output.get("failure_type"),
            reason=raw_output.get("reason"),
        )
        await emit(
            "knowledge_result",
            {
                "knowledge_base": raw_output.get("knowledge_base"),
                "status": raw_output.get("status"),
                "route": raw_output.get("route"),
                "run_id": raw_output.get("run_id"),
                "citations": raw_output.get("citations") or [],
                "failure_type": raw_output.get("failure_type"),
                "reason": raw_output.get("reason"),
            },
        )
    return observation


def _elapsed_ms(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000, 3)


async def _await_lock_task(task: asyncio.Task) -> None:
    """等待加锁任务完成，且取消时不放弃线程里的收尾。

    知识点：``asyncio.to_thread`` 被取消时底层线程仍会继续执行完 ``acquire_lock``，
    若此时直接放弃等待，线程稍后把锁写进 ``budget._lock`` 而 finally 里的
    ``release_lock`` 已经空转（那时 ``_lock`` 还是 None）→ 会话锁永久泄漏。
    这里用 ``asyncio.shield`` 把加锁变成不可取消的原子段；取消到来时先
    ``gather`` 等线程收尾，再由调用方的 finally 释放，保证顺序正确。
    """
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


async def _run_agent_inner(
    task: str,
    session_id: str,
    *,
    max_steps: int | None = None,
    on_event: EventCallback | None = None,
    llm_call: LLMCallable = call_llm,
    tool_executor: ToolExecutor = execute_tool_async,
    budget: StepBudget | None = None,
    meter: UsageMeter,
) -> str:
    """ReAct 主循环；由 :func:`run_agent` 包一层用量计量后调用。"""
    max_steps = _resolve_max_steps(max_steps, budget)
    if budget is None:
        budget = StepBudget(session_id, max_steps)

    current_step: int | None = None

    async def emit(event_type, data):
        log_data = {
            key: value
            for key, value in data.items()
            if key not in {"timestamp", "event", "session_id", "step"}
        }
        log_event(event_type, session_id, current_step, **log_data)
        if on_event:
            await on_event(event_type, data)

    history_manager = HistoryManager(budget, task, emit, llm_call, session_id)
    history = await history_manager.load()

    # 知识点：异常透传。改造前把 SessionBusyError 转成 RuntimeError，导致 409 不可达。
    # LLM 连续失败次数：超过 llm_max_retries 即停止，避免最多再跑 max_steps 次付费调用。
    llm_failures = 0
    # 把加锁一并放进 try/finally：即使取消发生在加锁过程中，也能保证释放一定执行。
    lock_task: asyncio.Task | None = None
    try:
        lock_task = asyncio.create_task(asyncio.to_thread(budget.acquire_lock))
        await _await_lock_task(lock_task)

        for step in range(1, max_steps + 1):
            current_step = step
            history_manager.current_step = current_step
            _consume_step(budget)
            await emit("step_start", {"step": step})

            try:
                llm_messages = [m for m in history if m.get("role") != "system"]
                started_at = time.perf_counter()
                step_prompt_tokens = meter.prompt_tokens
                step_completion_tokens = meter.completion_tokens
                response_text = await llm_call(llm_messages, None, session_id, current_step)
                llm_failures = 0
                await emit("llm_complete", {"duration_ms": _elapsed_ms(started_at)})
                delta_prompt, delta_completion = meter.delta_since(
                    step_prompt_tokens, step_completion_tokens
                )
                if delta_prompt or delta_completion:
                    await emit(
                        "llm_token_usage",
                        {
                            "step": step,
                            "prompt_tokens": delta_prompt,
                            "completion_tokens": delta_completion,
                            "total_tokens": delta_prompt + delta_completion,
                            "prompt_tokens_total": meter.prompt_tokens,
                            "completion_tokens_total": meter.completion_tokens,
                            "cost_cny_total": meter.cost_cny,
                        },
                    )
            except Exception as error:
                llm_failures += 1
                # 事件会经 SSE 下发到客户端：只回吐异常类型，绝不把 str(exc)
                # 原样带出去（上游异常文本可能含 URL / 密钥）。
                await emit("llm_error", {"error": type(error).__name__})
                if llm_failures > LLM_MAX_RETRIES:
                    await emit(
                        "llm_retries_exhausted",
                        {"failures": llm_failures, "limit": LLM_MAX_RETRIES},
                    )
                    raise LlmRetriesExhausted(
                        f"LLM 连续失败 {llm_failures} 次，超过上限 {LLM_MAX_RETRIES}"
                    ) from error
                # 只保留一条明确的用户提示（不再同时塞「错误」+「continue」两条），
                # 避免历史被重复的失败噪声撑大、再次触发昂贵的上下文压缩。
                history = await history_manager.append_and_save(
                    history, "user", f"LLM 调用失败（{type(error).__name__}），请继续任务。"
                )
                continue

            history = await history_manager.append_and_save(history, "assistant", response_text)

            try:
                llm_result = parse_response(response_text)
            except Exception as error:
                await emit("parse_error", {"error": str(error)})
                history = await history_manager.append_and_save(
                    history, "user", f"解析错误：{error!s}。请严格按照格式输出。"
                )
                continue

            if EMIT_THOUGHT and llm_result.thought:
                await emit("thought", {"thought": llm_result.thought})
            if llm_result.final_answer:
                await emit("final_answer", {"answer": llm_result.final_answer})
                return llm_result.final_answer

            observation = await _execute_action(llm_result, tool_executor, emit)
            history = await history_manager.append_and_save(history, "user", observation)

        raise MaxStepsExceeded(f"达到最大步数 {max_steps}，请增加最大步数或优化任务。")

    finally:
        # 无论正常结束、异常还是客户端取消，都先等加锁线程收尾再释放锁。
        if lock_task is not None and not lock_task.done():
            await asyncio.gather(lock_task, return_exceptions=True)
        await asyncio.to_thread(budget.release_lock)


async def run_agent(
    task: str,
    session_id: str,
    *,
    max_steps: int | None = None,
    on_event: EventCallback | None = None,
    llm_call: LLMCallable = call_llm,
    tool_executor: ToolExecutor = execute_tool_async,
    budget: StepBudget | None = None,
    usage_sink: dict[str, Any] | None = None,
    memory: LongTermMemory | None = None,
) -> str:
    """执行一个 ReAct 任务；依赖可注入，便于测试和嵌入其他应用。

    Args:
        usage_sink: 可选的 dict，函数返回/抛出前会把本次 run 的 token 与成本写进去。
        memory: 可选的长期记忆。提供时会（1）把召回的相关背景注入任务文本，
            （2）在成功结束时把「任务 → 结论」写成一条幂等记忆。默认 ``None``，
            既有调用路径完全不受影响。

    Raises:
        MaxStepsExceeded: 达到最大步数
        BudgetExceeded: 会话步骤预算耗尽
        AgentError: 其余业务异常（见 ``errors.py``）
    """
    meter = UsageMeter()
    started_at = time.perf_counter()
    effective_task = task
    if memory is not None:
        # 知识点：记忆是「增强」而非「必需」。召回失败降级为无记忆，绝不阻断主流程。
        try:
            effective_task = memory.enrich_task(task, session_id=session_id)
        except Exception as error:
            log_event("memory_recall_error", session_id, error=type(error).__name__)
    result: str | None = None
    try:
        with meter_run(meter):
            result = await _run_agent_inner(
                effective_task,
                session_id,
                max_steps=max_steps,
                on_event=on_event,
                llm_call=llm_call,
                tool_executor=tool_executor,
                budget=budget,
                meter=meter,
            )
            return result
    finally:
        snapshot = meter.snapshot()
        snapshot["duration_ms"] = round((time.perf_counter() - started_at) * 1000, 1)
        if usage_sink is not None:
            usage_sink.update(snapshot)
        if memory is not None and result is not None:
            try:
                # 记忆后端可能是 SQLite，放到线程里写，避免阻塞事件循环。
                await asyncio.to_thread(memory.record_run, task, result, session_id=session_id)
            except Exception as error:
                log_event("memory_write_error", session_id, error=type(error).__name__)
        if meter.calls:
            log_event("usage_summary", session_id, **snapshot)
            if on_event is not None:
                try:
                    await on_event("usage_summary", snapshot)
                except Exception as error:
                    log_event(
                        "event_callback_error", session_id, stage="usage_summary", error=str(error)
                    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description="运行文本处理 ReAct Agent")
    cli.add_argument("task", help="需要完成的任务")
    cli.add_argument("--session-id", required=True, help="Redis 中的会话标识")
    cli.add_argument("--max-steps", type=int, default=MAX_STEPS, help="最大执行步数")
    args = cli.parse_args()

    try:
        result = asyncio.run(run_agent(args.task, args.session_id, max_steps=args.max_steps))
        log_event(
            "agent_result",
            session_id=args.session_id,
            step=None,
            result=result,
            task=args.task,
        )
    except Exception as e:
        log_event(
            "agent_error",
            session_id=args.session_id,
            step=None,
            error=str(e),
            task=args.task,
        )
        raise
