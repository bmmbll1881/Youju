"""适配器契约：真实 Redis 的缓存、限流与队列语义。"""

from __future__ import annotations

import pytest

from tests.support import make_settings, unique
from youju.adapters.redis_cache import RedisCache

pytestmark = pytest.mark.adapter


async def test_ping_and_json_roundtrip():
    cache = RedisCache(make_settings())
    key = unique("cache")
    try:
        assert await cache.ping() is True
        assert await cache.get_json(key) is None
        await cache.set_json(key, {"answer": "带中文的值", "n": 3}, ttl=30)
        assert await cache.get_json(key) == {"answer": "带中文的值", "n": 3}
    finally:
        await cache.aclose()


async def test_invalid_json_and_non_object_are_treated_as_miss():
    cache = RedisCache(make_settings())
    key = unique("cache-bad")
    try:
        await cache._client.set(key, "not-json")
        assert await cache.get_json(key) is None
        await cache._client.set(key, "[1, 2]")
        assert await cache.get_json(key) is None
    finally:
        await cache._client.delete(key)
        await cache.aclose()


async def test_rate_limit_fixed_window():
    cache = RedisCache(make_settings())
    key = unique("tenant-rate")
    try:
        assert [await cache.allow(key, 2) for _ in range(3)] == [True, True, False]
        assert await cache.allow(unique("other-tenant"), 2) is True
    finally:
        await cache.aclose()


async def test_ttl_is_applied():
    cache = RedisCache(make_settings())
    key = unique("cache-ttl")
    try:
        await cache.set_json(key, {"v": 1}, ttl=60)
        assert await cache._client.ttl(key) > 0
    finally:
        await cache._client.delete(key)
        await cache.aclose()
