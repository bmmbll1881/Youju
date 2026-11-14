"""结构化日志：单行 JSON 写 stdout，带级别、trace_id 与递归脱敏。

解决什么问题
------------
改造前是 ``print(json.dumps(...))``：无级别、无链路 ID、同步阻塞，且有一个
``SENSITIVE_DEBUG`` 开关能把文件内容原文写进日志；键名黑名单也挡不住值里藏着的
``sk-`` 密钥 / Bearer token / ``?key=`` URL。

为什么这样设计
--------------
* **知识点：ContextVar 协程上下文隔离**。trace_id 存在 ``ContextVar`` 里，并发请求
  各自独立、不会串号；由 API 中间件为每个请求生成并写进 ``X-Trace-Id`` 响应头。
* **知识点：脱敏 defence-in-depth**。键名黑名单 + 值递归扫描（密钥前缀 / Bearer /
  URL 查询参数）双层；文件类内容永远只记长度与 sha256 摘要，调试开关只保留兼容空壳。
* **兼容性硬约束**：``log_event(event_type, session_id, step=None, **extra)`` 签名不变，
  stdout 仍是「一次调用一行 JSON」，``_redact_sensitive`` / ``set_sensitive_debug`` 仍在。

关于异步写入的权衡
------------------
理想方案是 ``logging`` + ``QueueHandler``/``QueueListener`` 在后台线程落盘。但本项目
的测试用 ``capsys`` 捕获 ``sys.stdout``：后台线程无法保证在断言前排空队列，且线程里
持有的 stream 引用可能不是 capsys 替换后的对象，会丢日志。因此这里保留同步输出，
只把开销降到「一次 json.dumps + sha256」；改用 ``logging`` 做级别过滤，Handler 在
emit 时动态解析 ``sys.stdout``（不缓存构造时的 stream），既拿到级别语义又守住契约。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import uuid
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any

from text_react_agent.config import LOG_LEVEL

# 兼容旧调用方保留的空壳：永不记录原文，开关本身不再影响输出。
SENSITIVE_DEBUG = False

#: 键名黑名单：命中即整值替换为 [REDACTED]
_SENSITIVE_KEY_MARKERS = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "authorization",
)
#: 值扫描：sk- 前缀密钥 / Bearer token / URL 里的敏感查询参数
_SK_KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_URL_SECRET_RE = re.compile(
    r"([?&](?:key|token|secret|api_key|access_token|password)=)[^&\s]+", re.IGNORECASE
)


def set_sensitive_debug(flag: bool) -> None:
    """兼容旧 API：仅保留变量名，绝不再把敏感原文写进日志。"""
    global SENSITIVE_DEBUG
    SENSITIVE_DEBUG = bool(flag)


def _redact_sensitive(key: str, value: Any) -> Any:
    """按键名 + 值内容双层脱敏；保持原函数名、参数与返回形状。

    - API_KEY / token 类键：整值替换为 ``[REDACTED]``
    - 嵌套 dict / list / tuple：递归处理
    - content / file 类键：只记长度与 sha256 前 8 位，**永不记录原文**
    - 其余字符串：扫描 sk- 密钥、Bearer token、URL 敏感查询参数
    """
    key_lower = str(key).lower()

    if any(marker in key_lower for marker in _SENSITIVE_KEY_MARKERS):
        return "[REDACTED]"

    if isinstance(value, dict):
        return {k: _redact_sensitive(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        redacted = [_redact_sensitive(key, item) for item in value]
        return type(value)(redacted)

    if "content" in key_lower or "file" in key_lower:
        if isinstance(value, str):
            content = value.encode("utf-8")
        elif isinstance(value, bytes):
            content = value
        else:
            return f"<len={len(str(value))}>"
        sha256 = hashlib.sha256(content).hexdigest()[:8]
        return f"<len={len(content)} sha256={sha256}>"

    return _scan_value(value)


def _scan_value(value: Any) -> Any:
    """知识点：值递归扫描——键名黑名单挡不住藏在普通字符串里的凭据。"""
    if not isinstance(value, str):
        return value
    text = _SK_KEY_RE.sub("[REDACTED]", value)
    text = _BEARER_RE.sub(r"\1[REDACTED]", text)
    return _URL_SECRET_RE.sub(r"\1[REDACTED]", text)


# ---------------------------------------------------------------- trace_id

_TRACE_ID: ContextVar[str] = ContextVar("react_agent_trace_id", default="")


def new_trace_id() -> str:
    """生成一个新的链路 ID。"""
    return uuid.uuid4().hex


def bind_trace_id(trace_id: str) -> Token[str]:
    """把 trace_id 绑定当前协程上下文，返回用于复原的 Token。"""
    return _TRACE_ID.set(trace_id)


def reset_trace_id(token: Token[str]) -> None:
    """按 Token 复原上一个 trace_id（中间件 finally 使用）。"""
    _TRACE_ID.reset(token)


def current_trace_id() -> str:
    """返回当前协程上下文里的 trace_id；未绑定时为空串。"""
    return _TRACE_ID.get()


# ---------------------------------------------------------------- logging 输出

_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARN": logging.WARNING,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


class _StdoutJsonHandler(logging.Handler):
    """把已序列化的 JSON 行写到 stdout；运行期解析 sys.stdout 以兼容 capsys。"""

    def emit(self, record: logging.LogRecord) -> None:
        # 知识点：不缓存 stream 引用——capsys 替换的是 sys.stdout 对象本身。
        print(record.getMessage(), flush=True, file=sys.stdout)


_LOGGER = logging.getLogger("text_react_agent.events")
_LOGGER.propagate = False
_LOGGER.setLevel(_LEVELS.get(LOG_LEVEL.upper(), logging.INFO))
if not any(isinstance(handler, _StdoutJsonHandler) for handler in _LOGGER.handlers):
    _LOGGER.addHandler(_StdoutJsonHandler())


def log_event(
    event_type: str, session_id: str, step: str | int | None = None, **extra: Any
) -> None:
    """输出单行 JSON 日志到 stdout（签名与既有调用方保持兼容）。

    Args:
        event_type: 事件类型
        session_id: 会话 ID
        step: 可选，步骤名或步号（主循环传 int，压缩/诊断路径传 str）
        **extra: 额外键值对；``level`` 为保留关键字，用于指定日志级别
    """
    level_name = str(extra.pop("level", "INFO")).upper()
    levelno = _LEVELS.get(level_name, logging.INFO)

    log_entry: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level_name,
        "trace_id": current_trace_id(),
        "event": event_type,
        "session_id": session_id,
        "step": step,
    }

    for key, value in extra.items():
        if key in ("timestamp", "level", "trace_id", "event", "session_id", "step"):
            continue
        log_entry[key] = _redact_sensitive(key, value)

    _LOGGER.log(levelno, json.dumps(log_entry, default=str))


def log_warn(event_type: str, session_id: str, step: str | None = None, **extra: Any) -> None:
    """以 WARN 级别记录一条结构化日志。"""
    log_event(event_type, session_id, step, level="WARN", **extra)


def log_error(event_type: str, session_id: str, step: str | None = None, **extra: Any) -> None:
    """以 ERROR 级别记录一条结构化日志。"""
    log_event(event_type, session_id, step, level="ERROR", **extra)
