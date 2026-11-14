"""线程安全的 TTL + LRU 缓存，供文件读缓存等「有 staleness 上限」的场景复用。

解决什么问题
------------
``functools.lru_cache`` 只有容量、没有 TTL：文件被外部改写后，进程会一直返回旧内容，
除非显式 ``cache_clear()``（而全量清空会让其它无关文件的缓存一起失效）。

知识点：LRU + TTL 双策略、惰性删除、锁粒度
------------------------------------------
* ``OrderedDict`` 末尾表示「最近使用」，容量超限时从头部弹出最久未用的条目（LRU）；
* 每个条目带一个绝对 deadline，过期不在后台线程清理，而是在 ``get``/``set`` 触碰时
  「惰性」淘汰，避免定时器与锁竞争；
* ``get`` 命中会 ``move_to_end``，因此 LRU 顺序不再等于 deadline 顺序——过期扫描必须
  遍历整张 deadline 表，不能只看头部；
* 一把 ``RLock`` 覆盖「读-校验-改-淘汰」全过程，保证并发下不会返回半更新状态；
  RLock 而非 Lock 是因为 ``_evict`` 会在持有锁时被 ``set`` 内部再次调用。
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class TTLCache(Generic[K, V]):
    """有最大容量与统一 TTL 的线程安全缓存。

    Args:
        maxsize: 最大条目数（>=1）
        ttl_seconds: 条目存活秒数（>0）
    """

    def __init__(self, maxsize: int, ttl_seconds: float) -> None:
        if maxsize < 1:
            raise ValueError("maxsize 必须至少为 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须大于 0")
        self._maxsize = maxsize
        self._ttl = ttl_seconds
        self._data: OrderedDict[K, tuple[float, V]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def get(self, key: K, default: V | None = None) -> V | None:
        """取值；命中（且未过期）时刷新 LRU 顺序，过期则惰性删除并返回 default。"""
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self._misses += 1
                return default
            deadline, value = entry
            if deadline <= time.monotonic():
                self._data.pop(key, None)
                self._misses += 1
                return default
            self._data.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: K, value: V) -> None:
        """写入/覆盖一个条目，并触发过期扫描与容量淘汰。"""
        with self._lock:
            self._data[key] = (time.monotonic() + self._ttl, value)
            self._data.move_to_end(key)
            self._evict()

    def delete(self, key: K) -> None:
        """只删除一个键（用于「写入文件后精确失效」，避免全量清空）。"""
        with self._lock:
            self._data.pop(key, None)

    def delete_where(self, predicate: Callable[[K], bool]) -> int:
        """按谓词批量删除并返回删除条数。

        知识点：**批量失效不要「先取快照再逐个删」**——两次操作之间可能有并发写入，
        且每次 ``delete`` 都要重新拿锁。这里在**同一把锁内**完成筛选与删除，
        既是原子的，也少 n-1 次加解锁（文件缓存按前缀失效就靠它）。
        """
        with self._lock:
            victims = [key for key in self._data if predicate(key)]
            for key in victims:
                self._data.pop(key, None)
            return len(victims)

    def clear(self) -> None:
        """清空全部条目（保留命中统计）。"""
        with self._lock:
            self._data.clear()

    def snapshot_keys(self) -> list[K]:
        """返回当前键的快照（列表而非视图，遍历时可安全调用 delete）。"""
        with self._lock:
            return list(self._data)

    def stats(self) -> dict[str, Any]:
        """返回缓存观测数据（大小、上限、TTL、命中/未命中）。"""
        with self._lock:
            return {
                "size": len(self._data),
                "maxsize": self._maxsize,
                "ttl_seconds": self._ttl,
                "hits": self._hits,
                "misses": self._misses,
            }

    def _evict(self) -> None:
        """惰性删除过期键 + LRU 容量淘汰（调用方已持有锁）。"""
        now = time.monotonic()
        for key in [k for k, (deadline, _) in self._data.items() if deadline <= now]:
            self._data.pop(key, None)
        while len(self._data) > self._maxsize:
            self._data.popitem(last=False)
