"""共享 fixtures：真实 PG / Redis、独立租户、示例语料与已建索引的知识库。"""

from __future__ import annotations

from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import text

from tests.support import (
    TEST_DSN,
    TEST_REDIS_URL,
    TenantCredentials,
    make_dependencies,
    make_settings,
    unique,
)
from youju.adapters.postgres import PostgresStore
from youju.adapters.redis_cache import RedisCache
from youju.domain.pipeline import IngestionPipeline

SAMPLE_DOCUMENT = """# 2025 年季度经营数据

## 营业收入

2025 年第三季度营业收入为 100 万元。
2025 年第二季度营业收入为 90 万元。
2025 年第三季度毛利率为 35%。
2025 年第二季度毛利率为 32%。

## 合同

合同约定任何一方提前终止合同，应按照合同约定承担违约责任。
"""


@pytest.fixture(scope="session")
def db_settings():
    return make_settings()


@pytest_asyncio.fixture
async def store(db_settings):
    instance = PostgresStore(db_settings)
    try:
        healthy = await instance.ping()
    except Exception as error:  # noqa: BLE001 - 环境问题要给出可读提示
        await instance.aclose()
        pytest.fail(f"PostgreSQL 不可用（{TEST_DSN}）：{error}")
    if not healthy:
        pytest.fail(f"PostgreSQL ping 失败：{TEST_DSN}")
    async with instance._engine.connect() as connection:
        table = (
            await connection.execute(text("SELECT to_regclass('public.document_blobs')"))
        ).scalar_one()
    if table is None:
        await instance.aclose()
        pytest.fail("缺少 document_blobs 表：请先执行 alembic upgrade head")
    try:
        yield instance
    finally:
        await instance.aclose()


@pytest_asyncio.fixture
async def cache(db_settings):
    instance = RedisCache(db_settings)
    try:
        healthy = await instance.ping()
    except Exception as error:  # noqa: BLE001
        await instance.aclose()
        pytest.fail(f"Redis 不可用（{TEST_REDIS_URL}）：{error}")
    if not healthy:
        pytest.fail(f"Redis ping 失败：{TEST_REDIS_URL}")
    try:
        yield instance
    finally:
        await instance.aclose()


@pytest_asyncio.fixture
async def tenant(store) -> TenantCredentials:
    api_key = unique("key")
    context = await store.bootstrap(unique("tenant"), api_key)
    return TenantCredentials(context=context, api_key=api_key)


@pytest_asyncio.fixture
async def kb_id(store, tenant) -> str:
    return await store.create_knowledge_base(tenant.context, unique("kb"))


@pytest_asyncio.fixture
async def ingested(store, cache, tenant, kb_id, db_settings) -> dict[str, Any]:
    """导入示例文档并激活索引；返回 kb_id / document_id / index_version_id。"""
    deps = make_dependencies(db_settings, store=store, cache=cache)
    try:
        result = await IngestionPipeline(deps).ingest(
            tenant.context, kb_id, "report.md", SAMPLE_DOCUMENT.encode("utf-8")
        )
    finally:
        await deps.models.aclose()
    return {"kb_id": kb_id, **result}


@pytest_asyncio.fixture
async def deps(store, cache, db_settings):
    """同一事件循环内的依赖集合；测试自己负责关闭 models.client。"""
    return make_dependencies(db_settings, store=store, cache=cache)
