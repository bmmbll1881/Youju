"""本地与「Redis / 进程内内存」双层步骤预算。

个人单机使用默认走内存后端，零外部依赖；设置 ``SESSION_BACKEND=redis``
可切回 Redis，用于多进程 / 多实例共享会话预算与历史。
"""

import json
import os
import threading
from typing import Any

import redis
from redis.exceptions import LockNotOwnedError


class BudgetExceeded(RuntimeError):
    """执行步骤超过预算时抛出。"""


class SessionBusyError(RuntimeError):
    """会话正在被其他进程占用时抛出。"""


class LocalBudget:
    """限制单个进程内的执行步数。"""

    def __init__(self, max_steps: int):
        if max_steps <= 0:
            raise ValueError("max_steps 必须大于 0")
        self.max_steps = max_steps
        self.current = 0

    def consume(self) -> int:
        self.current += 1
        if self.current > self.max_steps:
            raise BudgetExceeded(f"本地步骤已用 {self.current} 次，最大允许 {self.max_steps} 次")
        return self.current


class RedisBudget:
    """限制同一会话在多个进程或实例中的总步数。"""

    TTL_SECONDS = 3600

    def __init__(self, session_id: str, max_steps: int):
        if max_steps <= 0:
            raise ValueError("max_steps 必须大于 0")
        self.redis_client = redis.from_url(
            os.getenv("REDIS_URL", "redis://localhost:6379/0"), decode_responses=True
        )
        self.key = f"agent:budget:{session_id}"
        self.max_steps = max_steps

    def consume(self) -> int:
        current = int(self.redis_client.incr(self.key))
        self.redis_client.expire(self.key, self.TTL_SECONDS)
        if current > self.max_steps:
            raise BudgetExceeded(f"会话步骤已用 {current} 次，最大允许 {self.max_steps} 次")
        return current


class _MemoryLock:
    """把 ``threading.Lock`` 包装成 redis-py Lock 的接口（acquire / release）。"""

    def __init__(self, lock: threading.Lock) -> None:
        self._lock = lock

    def acquire(self, blocking: bool = True, blocking_timeout: float | None = None) -> bool:
        timeout = -1 if blocking_timeout is None else blocking_timeout
        return self._lock.acquire(blocking=blocking, timeout=timeout)

    def release(self) -> None:
        try:
            self._lock.release()
        except RuntimeError:
            # 锁已释放或从未持有：清理路径应为幂等，避免掩盖原始异常。
            pass


class MemoryStore:
    """进程内共享的键值与锁存储，模拟 Redis 的最小接口。

    单机部署用它即可，无需任何外部服务。所有写操作串行化到一把保护锁上，
    保证 ``incr`` 的原子语义。过期时间在此不实际淘汰（会话生命周期短），仅保留
    接口以与 ``RedisBudget`` 对齐。
    """

    def __init__(self) -> None:
        self._values: dict[str, Any] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def incr(self, key: str) -> int:
        with self._guard:
            value = int(self._values.get(key, 0)) + 1
            self._values[key] = value
            return value

    def expire(self, key: str, seconds: int) -> None:
        return None

    def get(self, key: str) -> Any:
        with self._guard:
            return self._values.get(key)

    def set(self, key: str, value: Any, ex: int | None = None) -> None:
        with self._guard:
            self._values[key] = value

    def delete(self, *keys: str) -> None:
        with self._guard:
            for key in keys:
                self._values.pop(key, None)

    def lock(
        self, name: str, timeout: int | None = None, thread_local: bool = False
    ) -> _MemoryLock:
        with self._guard:
            lock = self._locks.setdefault(name, threading.Lock())
        return _MemoryLock(lock)


#: 进程内唯一共享存储，让多个 StepBudget 实例像连同一个 Redis 那样共享计数与历史。
_MEMORY_STORE = MemoryStore()


class MemoryBudget:
    """基于内存存储的会话预算，接口与 ``RedisBudget`` 完全一致。"""

    TTL_SECONDS = 3600

    def __init__(self, session_id: str, max_steps: int):
        if max_steps <= 0:
            raise ValueError("max_steps 必须大于 0")
        self.redis_client = _MEMORY_STORE
        self.key = f"agent:budget:{session_id}"
        self.max_steps = max_steps

    def consume(self) -> int:
        current = int(self.redis_client.incr(self.key))
        self.redis_client.expire(self.key, self.TTL_SECONDS)
        if current > self.max_steps:
            raise BudgetExceeded(f"会话步骤已用 {current} 次，最大允许 {self.max_steps} 次")
        return current


class StepBudget:
    """同时检查本地预算和会话级预算；后端可为 Redis 或进程内内存。"""

    def __init__(self, session_id: str, max_steps: int, backend: str | None = None):
        self.session_id = session_id
        self._lock = None
        self.local = LocalBudget(max_steps)
        resolved = (backend or os.getenv("SESSION_BACKEND") or "memory").strip().lower()
        if resolved not in {"memory", "redis"}:
            raise ValueError(f"SESSION_BACKEND 只能是 memory 或 redis，收到：{resolved!r}")
        self.backend = resolved
        self.redis = (
            RedisBudget(session_id, max_steps)
            if resolved == "redis"
            else MemoryBudget(session_id, max_steps)
        )
        self.history_key = f"agent:history:{session_id}"
        self.max_steps = max_steps

    def consume(self) -> int:
        """先检查本地预算，超过时不再发起后端操作。"""
        self.local.consume()
        return self.redis.consume()

    def load_history(self) -> list[dict]:
        """读取会话历史，键不存在时返回空列表。"""
        raw = self.redis.redis_client.get(self.history_key)
        if raw is None:
            return []
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return []

    def save_history(self, messages: list[dict]):
        """保存会话历史，只保留 role 和 content 字段。"""
        clean_messages = [
            {"role": m.get("role"), "content": m.get("content")}
            for m in messages
            if isinstance(m, dict) and "role" in m and "content" in m
        ]
        self.redis.redis_client.set(
            self.history_key,
            json.dumps(clean_messages, ensure_ascii=False),
            ex=self.redis.TTL_SECONDS,
        )

    def clear_budget(self):
        """删除会话预算计数。"""
        self.redis.redis_client.delete(self.redis.key)
        self.local.current = 0

    def clear_history(self):
        """删除会话历史。"""
        self.redis.redis_client.delete(self.history_key)

    def clear(self) -> None:
        """Reset both persisted session keys and the local counter."""
        self.clear_budget()
        self.clear_history()

    def acquire_lock(self, lock_ttl: int = 30, blocking_timeout: int = 5):
        """获取会话锁；锁在超时后自动释放，避免死锁。"""
        if lock_ttl <= 0 or blocking_timeout <= 0:
            raise ValueError("时间必须大于 0")

        lock = self.redis.redis_client.lock(
            f"react-agent:lock:{self.session_id}",
            timeout=lock_ttl,
            thread_local=False,
        )

        if not lock.acquire(blocking=True, blocking_timeout=blocking_timeout):
            raise SessionBusyError(f"会话 {self.session_id} 正忙，请稍后重试")

        self._lock = lock

    def release_lock(self):
        """释放会话锁。"""
        if self._lock is not None:
            try:
                self._lock.release()
            except LockNotOwnedError:
                pass
            finally:
                self._lock = None

    def cleanup_on_interrupt(self):
        """CLI 中断时调用：清除预算并删除历史，释放锁。"""
        self.clear_budget()
        self.clear_history()
        self.release_lock()

    def cleanup_on_cancel(self) -> None:
        """服务端取消时调用：仅释放锁，保留历史和预算。"""
        self.release_lock()
