"""线程安全的通用 TTLCache：LRU + TTL 双策略缓存。

解决问题
--------
项目里已有多个「一次性缓存」：向量快照、Embedding 客户端、查询结果。它们各自用
``OrderedDict`` + 锁手写，缺少统一的 TTL / 容量 / 命中统计。本模块抽出可复用组件，
供查询结果缓存等场景直接使用。

设计要点（面试知识点）
----------------------
- **LRU + TTL 双策略**：``OrderedDict`` 维护访问顺序（末尾为最近使用），
  容量超限时从头部淘汰最久未使用；每个条目记录 ``expires_at``，读取时惰性过期。
- **惰性删除（lazy expiration）**：不额外起后台线程扫描，只在 ``get`` 时判断过期，
  实现简单且无定时器开销；代价是过期条目会占一点内存直到被访问或淘汰。
- **锁粒度**：整表一把 ``RLock``，临界区只做 O(1) 字典操作，锁竞争极小；
  ``RLock`` 允许 ``get`` 内部复用 ``_evict_expired_locked`` 而不自死锁。
- **缓存击穿 / 雪崩的应对**：TTL 之上由调用方按「键内容」自然过期（不同 query 键
  不同，不会同一时刻集体失效）；组件不缓存 ``None`` 穿透结果、不做自动回源刷新，
  由上层按 ``enable_query_cache`` 显式开关，默认关闭以规避一致性风险。
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any


@dataclass
class CacheStats:
    """缓存命中统计（可用于观测与容量调优）。"""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    size: int = 0
    maxsize: int = 0


@dataclass
class _Entry:
    value: Any
    expires_at: float


class TTLCache:
    """线程安全、带 TTL 与 LRU 淘汰的键值缓存。

    Args:
        maxsize: 最大条目数（<= 0 视为禁用缓存，``set`` 为空操作）。
        ttl_seconds: 条目存活秒数（<= 0 表示永不过期）。
    """

    def __init__(self, maxsize: int = 256, ttl_seconds: float = 30.0) -> None:
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._data: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def get(self, key: Hashable) -> Any | None:
        """返回值；未命中或已过期返回 ``None``（命中会把键移到 LRU 末尾）。"""
        with self._lock:
            if self.maxsize <= 0:
                self._misses += 1
                return None
            entry = self._data.get(key)
            if entry is None:
                self._misses += 1
                return None
            if self._is_expired(entry):
                # 知识点：惰性删除——过期条目在首次被 get 时才真正移除。
                self._data.pop(key, None)
                self._expirations += 1
                self._misses += 1
                return None
            self._data.move_to_end(key)
            self._hits += 1
            return entry.value

    def set(self, key: Hashable, value: Any) -> None:
        """写入/覆盖一个条目，并触发容量淘汰。"""
        with self._lock:
            if self.maxsize <= 0:
                return
            expires_at = (
                time.monotonic() + self.ttl_seconds if self.ttl_seconds > 0 else float("inf")
            )
            if key in self._data:
                self._data.pop(key)
            self._data[key] = _Entry(value=value, expires_at=expires_at)
            self._evict_locked()

    def clear(self) -> None:
        """清空所有条目（统计计数保留，便于观测失效联动是否生效）。"""
        with self._lock:
            self._data.clear()

    def stats(self) -> CacheStats:
        """返回当前命中/淘汰/过期等统计快照。"""
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._data),
                maxsize=self.maxsize,
            )

    def _is_expired(self, entry: _Entry) -> bool:
        return entry.expires_at <= time.monotonic()

    def _evict_locked(self) -> None:
        # 先淘汰已过期条目，再按 LRU 淘汰到不超过容量；两者都只在持锁临界区内做 O(n) 扫描。
        if self.ttl_seconds > 0:
            now = time.monotonic()
            expired = [key for key, entry in self._data.items() if entry.expires_at <= now]
            for key in expired:
                self._data.pop(key, None)
                self._expirations += 1
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)
            self._evictions += 1


__all__ = ["CacheStats", "TTLCache"]
