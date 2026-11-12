"""统一的错误分类：把内部异常翻译成「HTTP 状态码 + 可操作的用户提示」。

被 API（``/invoke``、SSE ``/stream``）与 OpenAI 兼容接口共用，避免同一处失败
在不同接口上给出不一致的反馈。
"""

from __future__ import annotations

import httpx

from text_react_agent.agent import MaxStepsExceeded, SessionBusyError
from text_react_agent.budget import BudgetExceeded
from text_react_agent.mcp_client import McpStartupError, McpToolError


def classify_error(exc: BaseException) -> tuple[int, str]:
    """把内部异常映射为 ``(HTTP 状态码, 可操作的用户提示)``。

    个人使用场景下 "500 server error" 完全无法自助排障，因此这里把常见失败
    （配置缺失、鉴权、限流、网络、超时、预算、知识库不可用）翻译成明确原因 + 修复建议。
    未知异常仍返回 500，但会带上原始消息，避免信息全部丢失。

    Args:
        exc: 待分类的异常

    Returns:
        ``(status_code, detail)``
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
                (
                    f"LLM 鉴权失败（HTTP {status}）：DEEPSEEK_API_KEY 无效或无权限，"
                    "请更新仓库根 .env 后重启"
                ),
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
