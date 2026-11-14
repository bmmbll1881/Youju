"""零依赖的安全层：API Key 鉴权、令牌桶限流、请求体上限、安全响应头与 CORS 策略。

解决什么问题
------------
服务默认暴露 ``/invoke`` / ``/stream`` / ``/v1/*`` / ``/ui`` / ``/metrics``，本地开发
零配置可用，但一旦放到共享网络就缺少鉴权、限流、请求体上限与浏览器侧防护头。

为什么这样设计
--------------
* **知识点：hmac.compare_digest 防时序攻击**。逐字节 ``==`` 比较会因短路时间差泄漏
  密钥前缀；常量时间比较消除该侧信道。``auth_api_key`` 为空时直接放行，保证默认部署
  行为不变。
* **知识点：令牌桶（threading.Lock + 单调时钟）**。按 session_id / IP 分桶，令牌按
  速率连续补充；满桶（空闲）可被惰性清理，避免分桶字典无限增长。
* **知识点：ASGI 层做请求体上限**。先看 ``Content-Length`` 立刻拒绝，再在流式
  ``receive`` 上累计字节兜底，超限回 413；纯 ASGI 中间件比业务端点更早介入。
* CORS 只在白名单非空时挂载，且禁止 ``*`` 与 credentials 同用。
"""

from __future__ import annotations

import hmac
import json
import threading
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from fastapi import HTTPException, Request

from text_react_agent import config as config_module

# 模块级常量：默认取 config 快照，测试中可用 monkeypatch 覆盖。
AUTH_API_KEY: str | None = config_module.config.auth_api_key
RATE_LIMIT_ENABLED: bool = config_module.config.rate_limit_enabled
RATE_LIMIT_PER_MINUTE: int = config_module.config.rate_limit_per_minute
MAX_BODY_BYTES: int = config_module.config.max_body_bytes
CORS_ALLOW_ORIGINS: tuple[str, ...] = config_module.config.cors_allow_origins

#: 浏览器侧最小安全响应头
SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]


# ---------------------------------------------------------------- 鉴权


def _provided_key(request: Request) -> str:
    """从 ``X-API-Key`` 或 ``Authorization: Bearer`` 中提取候选密钥。"""
    direct = request.headers.get("X-API-Key")
    if direct:
        return direct.strip()
    authorization = request.headers.get("Authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


async def require_api_key(request: Request) -> None:
    """FastAPI 依赖：``auth_api_key`` 为空时放行，否则常量时间比较。

    Raises:
        HTTPException: 401，密钥缺失或不匹配
    """
    expected = AUTH_API_KEY
    if not expected:
        return
    provided = _provided_key(request)
    # 知识点：hmac.compare_digest 常量时间比较，防时序侧信道逐字节猜密钥。
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="无效的 API Key")


# ---------------------------------------------------------------- 令牌桶限流


class _Bucket:
    """单个分桶的状态：剩余令牌数 + 上次补充时间。"""

    __slots__ = ("last", "tokens")

    def __init__(self, tokens: float, now: float) -> None:
        self.tokens = tokens
        self.last = now

    def consume(self, now: float, capacity: float, rate: float) -> bool:
        # 知识点：单调时钟不受系统时间回拨影响；令牌按经过时间连续补充。
        elapsed = max(0.0, now - self.last)
        self.tokens = min(capacity, self.tokens + elapsed * rate)
        self.last = now
        if self.tokens < 1.0:
            return False
        self.tokens -= 1.0
        return True


#: 分桶数量超过该阈值才做一次全表惰性清理，摊薄 O(n) 扫描成本。
_SWEEP_THRESHOLD = 256


class TokenBucket:
    """线程安全的、按 key 分桶的令牌桶限流器。"""

    def __init__(self, rate_per_minute: int) -> None:
        self.capacity = max(1, int(rate_per_minute))
        self.rate = self.capacity / 60.0  # 每秒补充的令牌数
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        """消耗一个令牌；返回是否允许该请求。"""
        now = time.monotonic()
        with self._lock:
            self._sweep(now)
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _Bucket(float(self.capacity), now)
                self._buckets[key] = bucket
            return bucket.consume(now, float(self.capacity), self.rate)

    def _sweep(self, now: float) -> None:
        """知识点：惰性清理空桶。分桶数量超阈值时，把「几乎回满（最多只消耗过 1 个
        令牌）」的空闲桶丢弃——丢弃它最多损失 1 个令牌的状态，换来字典大小有界，
        从而把按 session_id/IP 分桶的内存约束在「近期活跃」范围内。
        """
        if len(self._buckets) <= _SWEEP_THRESHOLD:
            return
        capacity = float(self.capacity)
        for key, bucket in list(self._buckets.items()):
            projected = min(capacity, bucket.tokens + max(0.0, now - bucket.last) * self.rate)
            if projected >= capacity - 1:
                del self._buckets[key]

    def clear(self) -> None:
        """清空所有分桶（测试隔离用）。"""
        with self._lock:
            self._buckets.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"buckets": len(self._buckets), "capacity": self.capacity}


_rate_limiter: TokenBucket | None = None
_rate_limiter_lock = threading.Lock()


def get_rate_limiter() -> TokenBucket:
    """按当前配置返回全局限流器（知识点：双重检查锁，避免并发重复创建）。"""
    global _rate_limiter
    wanted = max(1, RATE_LIMIT_PER_MINUTE)
    if _rate_limiter is None or _rate_limiter.capacity != wanted:
        with _rate_limiter_lock:
            if _rate_limiter is None or _rate_limiter.capacity != wanted:
                _rate_limiter = TokenBucket(wanted)
    return _rate_limiter


def _client_key(request: Request) -> str:
    """优先用会话 id 分桶，其次客户端 IP，最后兜底为固定键。"""
    session = request.headers.get("X-Session-Id")
    if session:
        return f"sid:{session}"
    if request.client is not None and request.client.host:
        return f"ip:{request.client.host}"
    return "anonymous"


async def rate_limit_guard(request: Request) -> None:
    """FastAPI 依赖：``rate_limit_enabled=False`` 时不生效；超限回 429。"""
    if not RATE_LIMIT_ENABLED:
        return
    if not get_rate_limiter().allow(_client_key(request)):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后重试")


# ---------------------------------------------------------------- 请求体上限 + 安全头


class _BodyTooLarge(Exception):
    """内部信号：流式读取请求体时超过上限。"""


def _content_length(headers: list[tuple[bytes, bytes]]) -> int | None:
    for name, value in headers:
        if name.lower() == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


def _with_security_headers(headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    result = list(headers)
    existing = {name.lower() for name, _ in result}
    for name, value in SECURITY_HEADERS.items():
        encoded = name.lower().encode("latin-1")
        if encoded not in existing:
            result.append((encoded, value.encode("latin-1")))
    return result


async def _send_413(send: Send) -> None:
    body = json.dumps({"detail": "请求体过大"}, ensure_ascii=False).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": _with_security_headers(headers),
        }
    )
    await send({"type": "http.response.body", "body": body})


class BodySizeLimitMiddleware:
    """纯 ASGI 中间件：``Content-Length`` + 流式累计双重限制，超限回 413。

    同时为所有响应注入安全响应头。纯 ASGI 而非 BaseHTTPMiddleware，是为了能直接
    包装 ``receive`` 并精确控制「响应是否已开始」，不影响 SSE 的断连检测语义。
    """

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = max(1, MAX_BODY_BYTES)
        declared = _content_length(list(scope.get("headers") or []))
        if declared is not None and declared > limit:
            await _send_413(send)
            return

        total = 0
        started = False

        async def guarded_receive() -> Message:
            nonlocal total
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b"") or b"")
                if total > limit:
                    raise _BodyTooLarge
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                message["headers"] = _with_security_headers(list(message.get("headers") or []))
            await send(message)

        try:
            await self.app(scope, guarded_receive, guarded_send)
        except _BodyTooLarge:
            if not started:
                await _send_413(send)


def cors_kwargs(origins: tuple[str, ...]) -> dict[str, Any] | None:
    """构造 CORS 参数；白名单为空返回 None（不挂载），通配 ``*`` 时禁用 credentials。"""
    if not origins:
        return None
    wildcard = "*" in origins
    return {
        "allow_origins": ["*"] if wildcard else [o for o in origins if o != "*"],
        # 知识点：通配 Origin + credentials 会被浏览器拒绝且不安全，二者禁止同用。
        "allow_credentials": not wildcard,
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["*"],
    }
