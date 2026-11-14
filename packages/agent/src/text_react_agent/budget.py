"""本地与「Redis / 进程内内存 / SQLite」三层会话步骤预算与键值存储。

解决什么问题
------------
改造前 ``MemoryStore`` / ``SqliteStore`` 的 ``expire()`` 是空实现、``_values`` 与 ``_locks``
无淘汰，配合 OpenAI 兼容接口的匿名 session_id 无限生成，进程内存会无界增长；
``RedisBudget`` 每次实例化都 ``redis.from_url()`` 新建连接池；TTL 硬编码 3600 与配置脱节。

为什么这样设计
--------------
* **知识点：LRU + TTL 双策略、惰性删除、锁粒度**。用 ``OrderedDict`` 维护最近使用顺序，
  TTL 到点后在 ``get/incr/set`` 时「惰性」淘汰（无需后台线程），容量超限从最旧端弹出；
  ``_values`` 与 ``_locks`` 同步清理，一张 ``RLock`` 保护读改写原子性。
* **知识点：双重检查锁与连接池复用**。Redis 客户端按 URL 缓存，``threading.Lock`` 保护
  首次创建；缓存里同时保存 factory 引用，monkeypatch 换掉 ``redis.from_url`` 时自动失效，
  兼顾生产复用与测试隔离。
* 会话 TTL 从 ``Config.session_ttl_seconds`` 读取，不再是死配置。

个人单机默认走内存后端，零外部依赖；``SESSION_BACKEND=redis`` 可切到 Redis 共享会话。
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import redis
from redis.exceptions import LockNotOwnedError

from text_react_agent import config as config_module
from text_react_agent.errors import BudgetExceeded, SessionBusyError

#: SESSION_BACKEND=sqlite 时的默认库文件位置（工作区根的 data/ 下）。
DEFAULT_SQLITE_PATH = Path(__file__).resolve().parents[4] / "data" / "agent_sessions.sqlite3"


# ---------------------------------------------------------------- Redis 连接池复用

#: url -> (factory, client)。保存 factory 强引用并用 ``is`` 比较：测试 monkeypatch 后
#: factory 变成新对象，缓存自动失效；生产环境 factory 不变，客户端只创建一次。
_REDIS_CLIENTS: dict[str, tuple[Any, Any]] = {}
_REDIS_LOCK = threading.Lock()


def _redis_client(url: str) -> Any:
    """按 URL 复用 redis 客户端（知识点：双重检查锁，避免每次请求新建连接池）。"""
    factory = redis.from_url
    cached = _REDIS_CLIENTS.get(url)
    if cached is not None and cached[0] is factory:
        return cached[1]
    with _REDIS_LOCK:
        cached = _REDIS_CLIENTS.get(url)
        if cached is not None and cached[0] is factory:
            return cached[1]
        client = factory(url, decode_responses=True)
        _REDIS_CLIENTS[url] = (factory, client)
        return client


def reset_redis_clients() -> None:
    """清空客户端缓存（应用关闭 / 测试隔离时调用）。"""
    with _REDIS_LOCK:
        _REDIS_CLIENTS.clear()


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


class _CounterBudget:
    """会话级步数预算的共享实现：后端只需提供 redis-like 客户端。

    三个后端的 ``consume`` 语义完全一致（自增 -> 续期 -> 超限抛错），集中在此处，
    避免改动预算规则时要同步改三份。
    """

    # 知识点：TTL 不再硬编码，取自 Config.session_ttl_seconds；保持类属性形态，
    # 既有调用方（StepBudget.save_history 的 ``self.redis.TTL_SECONDS``）与测试均可用。
    TTL_SECONDS = config_module.config.session_ttl_seconds

    # 子类在 __init__ 里赋值；这里只做类型声明，让共享的 consume 骨架可被静态检查。
    # 后端只需满足 redis-like 的最小接口（incr / expire / get / set / delete / lock）。
    redis_client: Any
    key: str
    max_steps: int

    def consume(self) -> int:
        current = int(self.redis_client.incr(self.key))
        self.redis_client.expire(self.key, self.TTL_SECONDS)
        if current > self.max_steps:
            raise BudgetExceeded(f"会话步骤已用 {current} 次，最大允许 {self.max_steps} 次")
        return current


class RedisBudget(_CounterBudget):
    """限制同一会话在多个进程或实例中的总步数。"""

    def __init__(self, session_id: str, max_steps: int):
        if max_steps <= 0:
            raise ValueError("max_steps 必须大于 0")
        url = config_module.runtime_env("REDIS_URL", config_module.config.redis_url)
        self.redis_client = _redis_client(url)
        self.key = f"agent:budget:{session_id}"
        self.max_steps = max_steps


class _MemoryLock:
    """把 ``threading.Lock`` 包装成 redis-py Lock 的接口（acquire / release）。"""

    def __init__(self, lock: threading.Lock) -> None:
        self._lock = lock

    def acquire(self, blocking: bool = True, blocking_timeout: float | None = None) -> bool:
        timeout = -1 if blocking_timeout is None else blocking_timeout
        return self._lock.acquire(blocking=blocking, timeout=timeout)

    def release(self) -> None:
        # 锁已释放或从未持有：清理路径应为幂等，避免掩盖原始异常。
        with contextlib.suppress(RuntimeError):
            self._lock.release()


class _BoundedStore:
    """有界进程内键值存储：TTL 惰性淘汰 + LRU 容量上限 + 锁表同步清理。

    知识点：LRU + TTL 双策略、惰性删除、锁粒度。
    - ``OrderedDict`` 的末尾是最近使用，淘汰从最旧端（头部）弹出；
    - deadline 到期不在后台清理，而在 ``get/incr/set`` 触碰该 key 时惰性淘汰；
    - 因为 ``move_to_end`` 会打乱「按 deadline 排序」，过期扫描需遍历 ``_deadlines``；
    - 一张 ``RLock`` 覆盖全部状态，保证 ``incr`` 的读-改-写是原子的。

    子类只需覆盖 ``_persist_set`` / ``_persist_delete`` 即可接入落盘后端。
    """

    def __init__(self, max_keys: int, initial: dict[str, Any] | None = None) -> None:
        self._max_keys = max(1, max_keys)
        self._values: OrderedDict[str, Any] = OrderedDict(initial or {})
        self._deadlines: dict[str, float] = {}
        self._locks: OrderedDict[str, threading.Lock] = OrderedDict()
        self._guard = threading.RLock()
        self._trim()

    def _now(self) -> float:
        return time.monotonic()

    @staticmethod
    def _lock_name_for(key: str) -> str | None:
        parts = key.split(":")
        return f"react-agent:lock:{parts[-1]}" if len(parts) >= 3 else None

    def _drop(self, key: str) -> None:
        self._values.pop(key, None)
        self._deadlines.pop(key, None)
        lock_name = self._lock_name_for(key)
        if lock_name is not None:
            held = self._locks.get(lock_name)
            # 正在被持有的锁不能删：否则下一个请求会新建一把锁，互斥语义失效。
            if held is not None and not held.locked():
                self._locks.pop(lock_name, None)
        self._persist_delete(key)

    def _purge(self, key: str) -> None:
        deadline = self._deadlines.get(key)
        if deadline is not None and deadline <= self._now():
            self._drop(key)

    def _touch(self, key: str) -> None:
        if key in self._values:
            self._values.move_to_end(key)

    def _trim(self) -> None:
        for key in [k for k, deadline in self._deadlines.items() if deadline <= self._now()]:
            self._drop(key)
        while len(self._values) > self._max_keys:
            oldest, _ = next(iter(self._values.items()))
            self._drop(oldest)
        while len(self._locks) > self._max_keys:
            self._locks.popitem(last=False)

    def incr(self, key: str) -> int:
        with self._guard:
            self._purge(key)
            value = int(self._values.get(key, 0)) + 1
            self._set(key, value)
            return value

    def expire(self, key: str, seconds: int) -> None:
        with self._guard:
            if key in self._values:
                # 知识点：expire 是「续期」，不是删除；到点后由 _purge 惰性淘汰。
                self._deadlines[key] = self._now() + max(0, seconds)

    def get(self, key: str) -> Any:
        with self._guard:
            self._purge(key)
            self._touch(key)
            return self._values.get(key)

    def set(self, key: str, value: Any, ex: int | None = None) -> None:
        with self._guard:
            self._set(key, value)
            if ex is not None:
                self._deadlines[key] = self._now() + max(0, ex)

    def _set(self, key: str, value: Any) -> None:
        self._values[key] = value
        self._values.move_to_end(key)
        self._persist_set(key, value)
        self._trim()

    def delete(self, *keys: str) -> None:
        with self._guard:
            for key in keys:
                self._drop(key)

    def lock(
        self, name: str, timeout: int | None = None, thread_local: bool = False
    ) -> _MemoryLock:
        with self._guard:
            lock = self._locks.get(name)
            if lock is None:
                lock = threading.Lock()
                self._locks[name] = lock
            else:
                self._locks.move_to_end(name)
            while len(self._locks) > self._max_keys:
                self._locks.popitem(last=False)
        return _MemoryLock(lock)

    def _persist_set(self, key: str, value: Any) -> None:
        """持久化钩子（内存后端为空实现）。"""

    def _persist_delete(self, key: str) -> None:
        """持久化钩子（内存后端为空实现）。"""


class MemoryStore(_BoundedStore):
    """进程内共享的键值与锁存储，模拟 Redis 的最小接口。

    单机部署用它即可，无需任何外部服务。``max_keys`` 默认取 ``Config.session_max_keys``。
    """

    def __init__(self, max_keys: int | None = None) -> None:
        limit = config_module.config.session_max_keys if max_keys is None else max_keys
        super().__init__(limit)


#: 进程内唯一共享存储，让多个 StepBudget 实例像连同一个 Redis 那样共享计数与历史。
_MEMORY_STORE = MemoryStore()

#: SQLite 落盘存储（惰性单例），仅在 SESSION_BACKEND=sqlite 时创建。
_SQLITE_STORE: SqliteStore | None = None


class SqliteStore(_BoundedStore):
    """基于 sqlite3 的会话存储：重启后保留预算计数与对话历史。

    与 :class:`MemoryStore` 接口一致，额外把每个键的值与 TTL deadline 写入本地 SQLite
    文件，进程启动时自动加载。deadline 用墙钟时间（``time.time()``）存，才能跨重启比较。
    锁仍然只在进程内有效（多实例请用 redis）。
    """

    def __init__(self, db_path: Path, max_keys: int | None = None) -> None:
        import sqlite3

        self._path = db_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS expirations (key TEXT PRIMARY KEY, deadline REAL NOT NULL)"
        )
        self._conn.commit()
        initial = dict(self._conn.execute("SELECT key, value FROM sessions"))
        limit = config_module.config.session_max_keys if max_keys is None else max_keys
        super().__init__(limit, initial)
        # 预热 deadline；过期的键会在下一次触碰时惰性淘汰。
        for key, deadline in self._conn.execute("SELECT key, deadline FROM expirations"):
            if key in self._values:
                self._deadlines[key] = deadline

    @property
    def path(self) -> Path:
        return self._path

    def _now(self) -> float:
        return time.time()

    def expire(self, key: str, seconds: int) -> None:
        super().expire(key, seconds)
        with self._guard:
            deadline = self._deadlines.get(key)
            if deadline is not None:
                self._conn.execute(
                    "INSERT INTO expirations (key, deadline) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET deadline=excluded.deadline",
                    (key, deadline),
                )
                self._conn.commit()

    def _persist_set(self, key: str, value: Any) -> None:
        self._conn.execute(
            "INSERT INTO sessions (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self._conn.commit()

    def _persist_delete(self, key: str) -> None:
        self._conn.execute("DELETE FROM sessions WHERE key = ?", (key,))
        self._conn.execute("DELETE FROM expirations WHERE key = ?", (key,))
        self._conn.commit()


def get_sqlite_store(db_path: Path) -> SqliteStore:
    """获取（或首次创建）SQLite 存储单例。"""
    global _SQLITE_STORE
    if _SQLITE_STORE is None or _SQLITE_STORE.path != db_path:
        _SQLITE_STORE = SqliteStore(db_path)
    return _SQLITE_STORE


class MemoryBudget(_CounterBudget):
    """基于内存存储的会话预算，接口与 ``RedisBudget`` 完全一致。"""

    def __init__(self, session_id: str, max_steps: int):
        if max_steps <= 0:
            raise ValueError("max_steps 必须大于 0")
        self.redis_client = _MEMORY_STORE
        self.key = f"agent:budget:{session_id}"
        self.max_steps = max_steps


class SqliteBudget(_CounterBudget):
    """基于 SQLite 的会话预算，接口与 ``RedisBudget`` 完全一致，但重启后数据保留。"""

    def __init__(self, session_id: str, max_steps: int, db_path: Path | None = None):
        if max_steps <= 0:
            raise ValueError("max_steps 必须大于 0")
        if db_path is None:
            configured = config_module.runtime_env(
                "SESSION_SQLITE_PATH", config_module.config.session_sqlite_path
            )
            db_path = Path(configured) if configured else DEFAULT_SQLITE_PATH
        self.redis_client = get_sqlite_store(db_path)
        self.key = f"agent:budget:{session_id}"
        self.max_steps = max_steps


class StepBudget:
    """同时检查本地预算和会话级预算；后端可为 Redis / SQLite / 进程内内存。"""

    def __init__(self, session_id: str, max_steps: int, backend: str | None = None):
        self.session_id = session_id
        self._lock = None
        self.local = LocalBudget(max_steps)
        resolved = (
            (
                backend
                or config_module.runtime_env(
                    "SESSION_BACKEND", config_module.config.session_backend
                )
            )
            .strip()
            .lower()
        )
        if resolved not in {"memory", "sqlite", "redis"}:
            raise ValueError(f"SESSION_BACKEND 只能是 memory / sqlite / redis，收到：{resolved!r}")
        self.backend = resolved
        # 显式标注为共享基类，避免 mypy 按第一个分支把属性窄化成 RedisBudget。
        self.redis: _CounterBudget
        if resolved == "redis":
            self.redis = RedisBudget(session_id, max_steps)
        elif resolved == "sqlite":
            self.redis = SqliteBudget(session_id, max_steps)
        else:
            self.redis = MemoryBudget(session_id, max_steps)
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


__all__ = [
    "DEFAULT_SQLITE_PATH",
    "BudgetExceeded",
    "LocalBudget",
    "MemoryBudget",
    "MemoryStore",
    "RedisBudget",
    "SessionBusyError",
    "SqliteBudget",
    "SqliteStore",
    "StepBudget",
    "get_sqlite_store",
    "reset_redis_clients",
]
