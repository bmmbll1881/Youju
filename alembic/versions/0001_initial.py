"""初始 schema：租户隔离 + 版本化索引 + 按模型分表的 pgvector 混合检索。

设计要点
--------
* ``tenant_id`` 出现在所有业务表上，配合 **FORCE ROW LEVEL SECURITY** 在数据库层强制隔离。
  FORCE 是必须的：应用账号同时是建表者（owner），普通 ENABLE RLS 对 owner 不生效；
  生产更规范的做法是拆分迁移角色与应用角色，这里先用 FORCE 保证隔离不被绕过。
* **chunks 不再是一张固定表**：向量列维度由运行时嵌入模型决定，按
  ``sha256(model|dim)`` 生成 ``chunks_<hash>`` 表，每张表有自己的 ``vector(N)`` 列、
  HNSW 索引、tsvector 列与 RLS 策略。换模型不需要 Alembic 迁移，只需要新建索引版本。
* ``chunk_tables`` 是全局元数据表（无 tenant_id），记录已创建的表与对应模型/维度；
  ``index_versions.chunk_table`` 指向该版本使用的表，检索时按激活版本定位。
* ``CREATE EXTENSION vector`` 仍是迁移的一部分（DDL 前置），但具体维度的表在运行时创建。
* **原始文件不再需要 MinIO**：``document_blobs`` 以内容哈希为主键把原始字节存在同库
  （``bytea`` 由 TOAST 外置），与 documents 同一事务写入、同样受 RLS 隔离，
  ``GET /v1/documents/{id}/content`` 可回取原件。取消了一个只写不读的组件。

Revision ID: 0001
Revises:
Create Date: 2026-11-15
"""

from __future__ import annotations

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

RLS_TABLES = (
    # api_keys 故意不启用 RLS：它是身份解析表，必须先按 key_hash 找到 tenant_id，
    # 才能设置 app.tenant_id；否则形成循环依赖。它只返回 tenant_id 与 label，不含业务数据。
    "knowledge_bases",
    "documents",
    "document_blobs",
    "index_versions",
    "runs",
    "audit_log",
)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    op.execute(
        """
        CREATE TABLE tenants (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            name text NOT NULL UNIQUE,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE api_keys (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            key_hash text NOT NULL UNIQUE,
            label text NOT NULL DEFAULT '',
            scopes jsonb NOT NULL DEFAULT '["query","ingest"]'::jsonb,
            revoked_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE knowledge_bases (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            name text NOT NULL,
            active_index_version_id uuid,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (tenant_id, name)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE documents (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            kb_id uuid NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
            filename text NOT NULL,
            content_sha256 text NOT NULL,
            status text NOT NULL DEFAULT 'ready',
            page_count int NOT NULL DEFAULT 0,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (tenant_id, kb_id, content_sha256)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE document_blobs (
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            sha256 text NOT NULL,
            content bytea NOT NULL,
            size_bytes int NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (tenant_id, sha256)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE index_versions (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            kb_id uuid NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
            status text NOT NULL DEFAULT 'building',
            chunk_count int NOT NULL DEFAULT 0,
            embedding_model text NOT NULL,
            embedding_dim int NOT NULL,
            chunk_table text NOT NULL DEFAULT '',
            created_at timestamptz NOT NULL DEFAULT now(),
            activated_at timestamptz
        )
        """
    )
    op.execute(
        """
        CREATE TABLE chunk_tables (
            table_name text PRIMARY KEY,
            embedding_model text NOT NULL,
            embedding_dim int NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE runs (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            kb_id uuid REFERENCES knowledge_bases(id) ON DELETE SET NULL,
            question text NOT NULL,
            route text NOT NULL,
            answer text,
            citations_json jsonb NOT NULL DEFAULT '[]'::jsonb,
            evidence_json jsonb NOT NULL DEFAULT '[]'::jsonb,
            failure_type text,
            reason text,
            trace_id text NOT NULL,
            latency_ms int NOT NULL DEFAULT 0,
            usage_json jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE audit_log (
            id bigserial PRIMARY KEY,
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            actor text NOT NULL,
            action text NOT NULL,
            resource text NOT NULL DEFAULT '',
            trace_id text NOT NULL DEFAULT '',
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )

    op.execute("CREATE INDEX runs_trace_idx ON runs (tenant_id, trace_id)")
    op.execute("CREATE INDEX audit_tenant_time_idx ON audit_log (tenant_id, created_at DESC)")
    op.execute("CREATE INDEX index_versions_kb_idx ON index_versions (tenant_id, kb_id, status)")

    for table in RLS_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant_isolation ON {table} USING "
            "(tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)"
        )


def downgrade() -> None:
    bind = op.get_bind()
    dynamic = bind.exec_driver_sql(
        "SELECT table_name FROM chunk_tables"
    ).fetchall()
    for (table_name,) in dynamic:
        if table_name.startswith("chunks_") and table_name.replace("chunks_", "").isalnum():
            op.execute(f"DROP TABLE IF EXISTS {table_name} CASCADE")
    op.execute("DROP TABLE IF EXISTS chunk_tables CASCADE")
    for table in reversed(RLS_TABLES):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    op.execute("DROP TABLE IF EXISTS api_keys CASCADE")
    op.execute("DROP TABLE IF EXISTS tenants CASCADE")
