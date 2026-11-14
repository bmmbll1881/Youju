"""结构化可观测性：JSON 日志、链路追踪 ID 与耗时打点。

解决问题
--------
改造前用 ``print(..., file=sys.stderr)`` 输出告警，既没有级别/时间戳，也无法被日志
系统采集；排查一次问答要跨十几个节点人工对时间。本模块提供：

- **JSON Formatter**：时间戳 / level / logger / event / trace_id / duration_ms，
  便于被 ELK / Loki 等按字段检索与聚合。
- **trace_id**：基于 ``contextvars.ContextVar``，在 async 并发请求间天然隔离，
  一次问答贯穿所有 stage 而无需到处透传参数（知识点：ContextVar 与 asyncio 任务上下文）。
- **timed()**：上下文管理器统一记录耗时与异常，节点只需 ``with timed("retrieve")``。

设计要点
--------
- 仅依赖标准库 ``logging``，不引入第三方，保持「零额外依赖」约束。
- ``configure_logging`` 幂等：重复调用不重复挂 handler，测试/lifespan 均可安全调用。
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

#: 当前协程/任务的链路 ID；ContextVar 在 async 任务间自动隔离，避免串号。
_TRACE_ID: ContextVar[str | None] = ContextVar("rag_trace_id", default=None)

_RESERVED = {"message", "asctime", "levelname", "name", "exc_info", "exc_text", "stack_info"}

#: LogRecord 自带的标准字段；其余键视为通过 ``extra`` 挂载的业务字段。
_STD_RECORD_KEYS = (
    frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()) | _RESERVED
)


class JsonFormatter(logging.Formatter):
    """把 LogRecord 序列化为单行 JSON，附加 trace_id 与自定义字段。

    知识点：结构化日志相比纯文本的优势是可被日志系统按 ``event`` / ``trace_id``
    / ``duration_ms`` 直接过滤聚合，而不是靠正则从自由文本里抠。
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        trace_id = current_trace_id()
        if trace_id:
            payload["trace_id"] = trace_id
        # 挂载在 record 上的自定义字段（event / duration_ms / status 等）一并输出
        for key, value in record.__dict__.items():
            if key not in _STD_RECORD_KEYS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def new_trace_id() -> str:
    """生成并绑定一个新的链路 ID，返回该 ID。"""
    value = uuid.uuid4().hex
    _TRACE_ID.set(value)
    return value


def bind_trace_id(trace_id: str | None) -> None:
    """绑定外部传入的链路 ID（如上游网关注入的 X-Request-ID）。"""
    _TRACE_ID.set(trace_id)


def current_trace_id() -> str | None:
    """读取当前上下文的链路 ID（未绑定时返回 None）。"""
    return _TRACE_ID.get()


def get_logger(name: str = "evidence_reflective_rag") -> logging.Logger:
    """返回项目统一命名空间下的 logger。"""
    return logging.getLogger(name)


def configure_logging(level: str = "INFO") -> None:
    """幂等地为根 logger 装配 JSON handler；``level`` 支持字符串或数值级别。"""
    root = logging.getLogger()
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    root.setLevel(numeric)
    # 知识点：幂等配置——重复调用（lifespan / 测试 / MCP 预热）不能叠加 handler，
    # 否则一条日志被打印多次。用自定义属性做标记。
    for handler in root.handlers:
        if getattr(handler, "_rag_json", False):
            handler.setLevel(numeric)
            return
    handler = logging.StreamHandler()
    handler.setLevel(numeric)
    handler.setFormatter(JsonFormatter())
    handler._rag_json = True  # type: ignore[attr-defined]
    root.addHandler(handler)


@contextmanager
def timed(event: str, *, logger: logging.Logger | None = None, **fields: Any) -> Iterator[None]:
    """记录一个 stage 的耗时与异常，退出时（含异常）自动打点。

    用法::

        with timed("retrieve", knowledge_base_id=kb_id):
            ...

    知识点：上下文管理器 ``try/finally`` 保证异常路径也能记录 ``duration_ms``
    与 ``status=error``，不吞异常（裸 ``raise`` 保留原始堆栈）。
    """
    log = logger or get_logger()
    start = time.perf_counter()
    try:
        yield
    except Exception as exc:
        duration = (time.perf_counter() - start) * 1000.0
        log.warning(
            "%s failed: %s",
            event,
            exc,
            extra={"event": event, "duration_ms": round(duration, 3), "status": "error", **fields},
            exc_info=True,
        )
        raise
    else:
        duration = (time.perf_counter() - start) * 1000.0
        log.info(
            "%s done",
            event,
            extra={"event": event, "duration_ms": round(duration, 3), "status": "ok", **fields},
        )


__all__ = [
    "JsonFormatter",
    "bind_trace_id",
    "configure_logging",
    "current_trace_id",
    "get_logger",
    "new_trace_id",
    "timed",
]
