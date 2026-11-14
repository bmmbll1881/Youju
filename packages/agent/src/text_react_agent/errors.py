"""统一的异常分层与错误码：把「内部失败」翻译成「HTTP 状态码 + 可安全回吐的提示」。

解决什么问题
------------
改造前异常类散落在 ``agent.py`` / ``budget.py`` / ``mcp_client.py``，``errors.py`` 反过来
import 这些模块才能做 ``isinstance``，而分类又靠 ``"DEEPSEEK_API_KEY" in str(exc)`` 这类
字符串匹配——上游异常文本里可能带 URL、密钥，既脆弱又会泄漏到客户端。

为什么这样设计
--------------
* **知识点：异常分层与稳定错误码**。所有业务异常收敛到一个基类 ``AgentError``，每个子类
  自带 ``code``（稳定机器可读码）、``http_status``、``public_message``（可安全回吐的用户提示）。
  这样 ``classify_error`` 只需 ``isinstance``，不再解析文本；错误码还能直接进指标与日志。
* **知识点：循环导入的 re-export 别名**。异常类只在 ``errors.py`` 定义，``agent`` / ``budget``
  / ``mcp_client`` 用 ``from ... import X`` 原样再导出，旧调用方
  ``from text_react_agent.agent import MaxStepsExceeded`` 不需要改，``isinstance`` 仍然成立。
* ``AgentError`` 继承 ``RuntimeError``：保持既有 ``except RuntimeError`` 与
  ``pytest.raises(RuntimeError)`` 的兼容性。

分类结果只返回 ``public_message``，**绝不把 ``str(exc)`` 原样回吐**；原始异常的类型/错误码
在服务端以结构化日志记录，便于排障而不泄漏给终端用户。
"""

from __future__ import annotations

from typing import Any

import httpx

from text_react_agent.logger import log_event

#: 未知异常的统一提示：带上 trace_id 线索，方便用户向管理员反馈
_GENERIC_PUBLIC_MESSAGE = "服务内部错误，请联系管理员并提供响应头中的 X-Trace-Id"


class AgentError(RuntimeError):
    """所有业务异常的基类。

    知识点：把「错误码 / HTTP 状态 / 对外文案」做成类属性，异常实例只携带内部细节
    （``str(exc)``），实现「对内详细、对外安全」的分层。子类可覆盖三个类属性；构造方式
    与内建异常一致（``AgentError("内部细节")``），也可用关键字临时覆盖属性。
    """

    code: str = "internal_error"
    http_status: int = 500
    public_message: str = _GENERIC_PUBLIC_MESSAGE

    def __init__(
        self,
        message: str = "",
        *,
        code: str | None = None,
        http_status: int | None = None,
        public_message: str | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if http_status is not None:
            self.http_status = http_status
        if public_message is not None:
            self.public_message = public_message


class ConfigurationError(AgentError):
    """服务端配置缺失/非法（缺 API Key、缺 LLM 端点等）。"""

    code = "configuration_error"
    http_status = 500
    public_message = "服务配置不完整，请联系管理员并提供响应头中的 X-Trace-Id"


class UpstreamAuthError(AgentError):
    """上游 LLM 鉴权失败（401 / 403）。"""

    code = "upstream_auth_error"
    http_status = 502
    public_message = "上游 LLM 鉴权失败，请联系管理员检查服务端凭据"


class UpstreamRateLimitError(AgentError):
    """上游 LLM 限流或额度不足（429）。"""

    code = "upstream_rate_limit"
    http_status = 429
    public_message = "上游 LLM 限流或额度不足，请稍后重试"


class UpstreamTimeoutError(AgentError):
    """上游 LLM 调用超时。"""

    code = "upstream_timeout"
    http_status = 504
    public_message = "上游 LLM 调用超时，请稍后重试"


class UpstreamResponseError(AgentError):
    """上游 LLM 返回内容格式异常（非 JSON / 缺字段）。"""

    code = "upstream_bad_response"
    http_status = 502
    public_message = "上游 LLM 返回内容格式异常，请稍后重试"


class KnowledgeBaseUnavailable(AgentError):
    """RAG 知识库服务不可用。"""

    code = "knowledge_base_unavailable"
    http_status = 503
    public_message = "知识库服务暂不可用，请稍后重试或运行 react-agent doctor 排查"


class LlmRetriesExhausted(AgentError):
    """ReAct 主循环里 LLM 连续失败次数超过上限。"""

    code = "llm_retries_exhausted"
    http_status = 503
    public_message = "LLM 连续调用失败，已停止重试，请稍后重试或联系管理员"


class EvaluationError(AgentError):
    """评测任务配置非法（缺字段、类型不符、套件为空、超出条数上限）。"""

    code = "evaluation_invalid"
    http_status = 400
    public_message = "评测任务配置非法，请检查 eval 套件文件"


class EvaluationRegression(AgentError):
    """回归对比未通过质量门槛（通过率下降 / 新增失败用例）。

    评测是自带工具而非对外接口，这里仍给稳定错误码与 200 级以外的状态，
    便于把「门禁失败」与「评测本身报错」在日志/CI 输出里区分开。
    """

    code = "evaluation_regression"
    http_status = 409
    public_message = "评测回归对比未达到质量门槛，详见对比报告"


class MemoryStoreError(AgentError):
    """长期记忆后端不可用或读写失败。"""

    code = "memory_store_error"
    http_status = 503
    public_message = "长期记忆服务暂不可用，请稍后重试或运行 react-agent doctor 排查"


class MemoryNotFound(AgentError):
    """按 id 更新/删除的记忆不存在（或已过期清理）。"""

    code = "memory_not_found"
    http_status = 404
    public_message = "指定的记忆条目不存在或已被清理"


# ---------------------------------------------------------------- 既有异常（保持原类名 / 构造方式）


class MaxStepsExceeded(AgentError):
    """达到最大推理步数。"""

    code = "max_steps_exceeded"
    http_status = 400
    public_message = "已达到最大推理步数，请简化任务或调大 MAX_STEPS 后重试"


class BudgetExceeded(AgentError):
    """会话步骤预算耗尽。"""

    code = "budget_exceeded"
    http_status = 429
    public_message = "会话步骤预算已用尽，请稍后重试或调大 MAX_STEPS"


class SessionBusyError(AgentError):
    """同一会话正被另一个请求占用。"""

    code = "session_busy"
    http_status = 409
    public_message = "该会话正被另一个请求占用，请稍后重试或换一个 session_id"


class McpStartupError(AgentError):
    """MCP 子进程启动或握手失败。"""

    code = "mcp_startup_error"
    http_status = 503
    public_message = KnowledgeBaseUnavailable.public_message


class McpToolError(AgentError):
    """MCP 工具返回 isError，携带服务端错误文本。"""

    code = "mcp_tool_error"
    http_status = 503
    public_message = KnowledgeBaseUnavailable.public_message


def classify_error(exc: BaseException) -> tuple[int, str]:
    """把内部异常映射为 ``(HTTP 状态码, 可安全回吐的用户提示)``。

    知识点：基于 ``isinstance`` / 异常属性的多态分类，替代脆弱且会泄密的字符串匹配。
    未知异常统一 500 + 通用提示；内部细节（异常类型、错误码）只写服务端日志。

    Args:
        exc: 待分类的异常

    Returns:
        ``(status_code, detail)``；``detail`` 永远不含 ``str(exc)`` 原文。
    """
    status, detail = _classify(exc)
    # 知识点：内部细节只进服务端结构化日志，绝不随响应体回吐给客户端。
    log_event(
        "error_classified",
        "system",
        level="WARN",
        error_type=type(exc).__name__,
        code=getattr(exc, "code", "unclassified"),
        http_status=status,
    )
    return status, detail


def _classify(exc: BaseException) -> tuple[int, str]:
    """纯分类逻辑，与日志副作用分离，便于单独测试。"""
    if isinstance(exc, AgentError):
        return exc.http_status, exc.public_message

    # 以下是第三方库异常：按类型映射，不读取 str(exc)（可能含 URL / 密钥）。
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (401, 403):
            return 502, UpstreamAuthError.public_message
        if status == 429:
            return 429, UpstreamRateLimitError.public_message
        return 502, "上游 LLM 服务返回错误，请稍后重试或联系管理员"
    if isinstance(exc, httpx.ConnectError):
        return 503, "无法连接上游 LLM 服务，请检查网络或服务端 CHAT_URL 配置"
    if isinstance(exc, (httpx.ReadTimeout, httpx.TimeoutException, TimeoutError)):
        return 504, UpstreamTimeoutError.public_message
    if isinstance(exc, (ConnectionError, OSError)):
        return 503, "上游服务连接失败，请稍后重试"
    return 500, _GENERIC_PUBLIC_MESSAGE


__all__ = [
    "AgentError",
    "BudgetExceeded",
    "ConfigurationError",
    "EvaluationError",
    "EvaluationRegression",
    "KnowledgeBaseUnavailable",
    "LlmRetriesExhausted",
    "MaxStepsExceeded",
    "McpStartupError",
    "McpToolError",
    "MemoryNotFound",
    "MemoryStoreError",
    "SessionBusyError",
    "UpstreamAuthError",
    "UpstreamRateLimitError",
    "UpstreamResponseError",
    "UpstreamTimeoutError",
    "classify_error",
]


# 让运行时能被当作「错误码表」读取（不含任何敏感信息）。
ERROR_CODE_TABLE: dict[str, dict[str, Any]] = {
    cls.code: {"http_status": cls.http_status, "public_message": cls.public_message}
    for cls in (
        ConfigurationError,
        UpstreamAuthError,
        UpstreamRateLimitError,
        UpstreamTimeoutError,
        UpstreamResponseError,
        KnowledgeBaseUnavailable,
        LlmRetriesExhausted,
        MaxStepsExceeded,
        BudgetExceeded,
        SessionBusyError,
        McpStartupError,
        McpToolError,
        EvaluationError,
        EvaluationRegression,
        MemoryStoreError,
        MemoryNotFound,
    )
}
