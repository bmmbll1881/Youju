"""Alembic 环境：SQLAlchemy 2.0 async engine + 原生 DDL 迁移。

迁移只用 ``op.execute`` 写 PostgreSQL DDL（pgvector / tsvector / RLS 用 SQL 表达最清楚），
因此不需要维护 ORM metadata，也不会出现「模型与迁移漂移」。
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context
from youju.config import get_settings

alembic_config = context.config
alembic_config.set_main_option("sqlalchemy.url", get_settings().database_url)
if alembic_config.config_file_name is not None:
    fileConfig(alembic_config.config_file_name)

target_metadata = None


def run_migrations_offline() -> None:
    context.configure(
        url=alembic_config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    connectable = async_engine_from_config(
        alembic_config.get_section(alembic_config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
