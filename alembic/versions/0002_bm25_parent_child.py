"""检索升级：BM25 倒排表 + 父子块 + 索引统计。

三处结构变化
------------
* ``chunk_postings``：BM25 的倒排索引。词表由应用层 ``domain/retrieval.tokenize``
  切好（中文二元组），这里只存 ``(chunk, term) -> tf``；``df`` 用它现场聚合，
  不再需要单独的词典表，也不会出现「词典与倒排不同步」。
* ``index_versions.unit_count`` / ``avg_unit_tokens``：BM25 的 N 与 avgdl。
  口径是**检索单元**（父块或单级块），子块只贡献 tf，不重复计入语料规模。
* 动态分表新增 ``token_count`` 列，并移除 ``tsv``：``ts_rank_cd`` 在中文语料下
  等价于整串字面匹配，已被 BM25 取代，留着只是双份存储与双份困惑。

动态分表不方便在这里逐个 ALTER（表名由模型哈希决定、可能在部署后新建），
因此列演进由 ``PostgresStore.ensure_chunk_table`` 的幂等 ``ADD COLUMN IF NOT EXISTS``
自愈；本迁移只负责全局表与既有分表的清理。

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-15
"""

from __future__ import annotations

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE index_versions ADD COLUMN IF NOT EXISTS unit_count int NOT NULL DEFAULT 0"
    )
    op.execute(
        "ALTER TABLE index_versions ADD COLUMN IF NOT EXISTS "
        "avg_unit_tokens real NOT NULL DEFAULT 1"
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS chunk_postings (
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            index_version_id uuid NOT NULL REFERENCES index_versions(id) ON DELETE CASCADE,
            document_id uuid NOT NULL,
            chunk_id uuid NOT NULL,
            term text NOT NULL,
            tf int NOT NULL,
            PRIMARY KEY (index_version_id, term, chunk_id)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS chunk_postings_doc_idx "
        "ON chunk_postings (index_version_id, document_id)"
    )
    op.execute("ALTER TABLE chunk_postings ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE chunk_postings FORCE ROW LEVEL SECURITY")
    op.execute(
        "CREATE POLICY tenant_isolation ON chunk_postings USING "
        "(tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)"
    )

    # 既有动态分表：补列、去 tsv。表名来自 chunk_tables，逐个校验前缀后再插值。
    bind = op.get_bind()
    tables = bind.exec_driver_sql("SELECT table_name FROM chunk_tables").fetchall()
    for (table,) in tables:
        if not str(table).startswith("chunks_"):
            continue
        op.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS token_count int NOT NULL DEFAULT 0")
        op.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS level text NOT NULL DEFAULT 'flat'")
        op.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS parent_id uuid")
        op.execute(f"DROP INDEX IF EXISTS {table}_tsv_idx")
        op.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS tsv")


def downgrade() -> None:
    bind = op.get_bind()
    tables = bind.exec_driver_sql("SELECT table_name FROM chunk_tables").fetchall()
    for (table,) in tables:
        if not str(table).startswith("chunks_"):
            continue
        op.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS token_count")
    op.execute("DROP TABLE IF EXISTS chunk_postings CASCADE")
    op.execute("ALTER TABLE index_versions DROP COLUMN IF EXISTS avg_unit_tokens")
    op.execute("ALTER TABLE index_versions DROP COLUMN IF EXISTS unit_count")
