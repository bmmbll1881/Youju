"""Redis 适配器：查询结果缓存与租户级限流。

状态全部外置才谈得上水平扩展：接入层无状态，多副本共享同一份缓存与配额。
"""

from __future__ import annotations

import json
import time
from typing import Any

import redis.asyncio as redis

from youju.config import Settings


class RedisCache:
    def __init__(self, settings: Settings) -> None:
        self._client = redis.from_url(settings.redis_url, decode_responses=True)
        self._default_ttl = settings.cache_ttl_seconds

    async def get_json(self, key: str) -> dict[str, Any] | None:
        raw = await self._client.get(key)
        if raw is None:
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    async def set_json(self, key: str, value: dict[str, Any], ttl: int) -> None:
        await self._client.set(
            key, json.dumps(value, ensure_ascii=False), ex=ttl or self._default_ttl
        )

    async def allow(self, key: str, limit_per_minute: int) -> bool:
        """固定窗口令牌计数：足够做租户配额，不引入额外组件。"""
        bucket = f"youju:rate:{key}:{int(time.time() // 60)}"
        current = await self._client.incr(bucket)
        if current == 1:
            await self._client.expire(bucket, 70)
        return current <= limit_per_minute

    async def ping(self) -> bool:
        return bool(await self._client.ping())

    async def aclose(self) -> None:
        await self._client.aclose()
