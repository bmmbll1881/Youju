"""PostgreSQL + pgvector：唯一事实源、RLS 隔离、**按模型分表的运行时维度自适应**。

换嵌入模型不再需要 Alembic 迁移：
``ensure_chunk_table(model, actual_dim)`` 按 ``sha256(model|dim)`` 生成稳定表名，
运行时创建 ``vector(N)`` 列 + HNSW 索引 + RLS 策略，并把表名记在
``index_versions.chunk_table``；检索时按激活索引版本定位分表，同时校验查询向量维度。

检索侧有两条独立通道，量的口径也刻意分开：

* **dense**：``1 - (embedding <=> qvec)``，HNSW 近邻；
* **lexical**：**BM25**。词表由 ``domain/retrieval.tokenize`` 在应用层切好（中文二元组），
  以 ``chunk_postings`` 倒排表落库，SQL 里按 ``idf × tf 饱和 × 长度归一`` 算分——
  而不是 ``ts_rank_cd``：Postgres 的 ``simple`` 配置不对中文分词，
  那条路在中文语料下等于整串字面匹配。

融合（RRF）在应用层做（``domain/retrieval.reciprocal_rank_fusion``），因为它是纯函数，
可以被单元测试钉死；SQL 只负责「按通道取前 N 名」。

分表名只含十六进制字符，SQL 插值前用正则二次校验，杜绝注入。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from youju.config import Settings
from youju.domain.retrieval import reciprocal_rank_fusion, term_frequencies, tokenize
from youju.ports import (
    ChunkDraft,
    DimensionMismatch,
    Evidence,
    ModelIdentityMismatch,
    QuerySpec,
    RunRecord,
    SearchOptions,
    SourceRef,
    TenantContext,
)

CHUNK_TABLE_RE = re.compile(r"^chunks_[0-9a-f]{16}$")


def chunk_table_name(model: str, dimensions: int) -> str:
    """模型 + 实际维度 → 稳定表名。维度不同或模型不同必然落到不同表。"""
    digest = hashlib.sha256(f"{model}|{dimensions}".encode()).hexdigest()[:16]
    return f"chunks_{digest}"


CHUNK_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS {table} (
    id uuid PRIMARY KEY,
    tenant_id uuid NOT NULL,
    index_version_id uuid NOT NULL REFERENCES index_versions(id) ON DELETE CASCADE,
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal int NOT NULL,
    text text NOT NULL,
    heading_path text NOT NULL DEFAULT '',
    page_no int,
    char_start int,
    char_end int,
    bbox_json jsonb,
    embedding vector({dim}),
    level text NOT NULL DEFAULT 'flat',
    parent_id uuid,
    token_count int NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now()
)
"""

# 列演进的自愈 DDL：老分表不需要人工迁移，首次建索引版本时补齐缺的列（幂等）。
CHUNK_TABLE_UPGRADE_SQL = (
    "ALTER TABLE {table} ADD COLUMN IF NOT EXISTS level text NOT NULL DEFAULT 'flat'",
    "ALTER TABLE {table} ADD COLUMN IF NOT EXISTS parent_id uuid",
    "ALTER TABLE {table} ADD COLUMN IF NOT EXISTS token_count int NOT NULL DEFAULT 0",
)

DENSE_SQL = """
WITH q(qid, vec) AS (VALUES {values}),
hits AS (
    SELECT q.qid AS qid,
           COALESCE(c.parent_id, c.id) AS unit_id,
           (1 - (c.embedding <=> q.vec)) AS score,
           c.text AS text
    FROM q
    CROSS JOIN LATERAL (
        SELECT leaf.id, leaf.parent_id, leaf.embedding, leaf.text
        FROM {table} AS leaf
        WHERE leaf.index_version_id = :idx
          AND leaf.level <> 'parent'
          AND leaf.embedding IS NOT NULL
        ORDER BY leaf.embedding <=> q.vec, leaf.text
        LIMIT :cand
    ) AS c
),
best AS (
    SELECT qid, unit_id, MAX(score) AS score, MIN(text) AS tiebreak
    FROM hits GROUP BY qid, unit_id
),
ranked AS (
    SELECT qid, unit_id, score,
           row_number() OVER (PARTITION BY qid ORDER BY score DESC, tiebreak) AS rank
    FROM best
)
SELECT qid, unit_id, score, rank FROM ranked WHERE rank <= :cand ORDER BY qid, rank
"""

# BM25：idf 用倒排表内的真实文档频率，df 与 N 都按「单元（父块 / 单级块）」口径统计，
# 子块只贡献 tf，不单独计入语料规模——否则父子两级会把同一个词算两遍。
BM25_SQL = """
WITH qterm(qid, term) AS (VALUES {values}),
leaf AS (
    SELECT c.id, c.text, COALESCE(par.token_count, c.token_count) AS unit_len,
           COALESCE(c.parent_id, c.id) AS unit_id
    FROM {table} AS c
    LEFT JOIN {table} AS par ON par.id = c.parent_id
    WHERE c.index_version_id = :idx AND c.level <> 'parent'
),
df AS (
    -- df 必须按**单元**去重：N 是单元数，若按子块计数，df 可能大于 N，
    -- 于是 ln(1 + (N-df+0.5)/(df+0.5)) 变负，BM25 分数整体翻转，排序彻底失真。
    SELECT p.term, COUNT(DISTINCT l.unit_id) AS df
    FROM chunk_postings AS p
    JOIN leaf AS l ON l.id = p.chunk_id
    WHERE p.index_version_id = :idx AND p.term IN ({terms})
    GROUP BY p.term
),
scored AS (
    SELECT qt.qid AS qid, l.unit_id AS unit_id,
           MIN(l.text) AS tiebreak,
           ROUND(SUM(
               ln(1 + (:total_units - df.df + 0.5) / (df.df + 0.5))
               * (p.tf * (:k1 + 1))
               / (p.tf + :k1 * (1 - :b + :b * (l.unit_len::float / :avgdl)))
           )::numeric, 6)::float8 AS score
    FROM qterm AS qt
    JOIN chunk_postings AS p ON p.index_version_id = :idx AND p.term = qt.term
    JOIN leaf AS l ON l.id = p.chunk_id
    JOIN df ON df.term = qt.term
    WHERE l.unit_len > 0
    GROUP BY qt.qid, l.unit_id
),
ranked AS (
    SELECT qid, unit_id, score,
           row_number() OVER (PARTITION BY qid ORDER BY score DESC, tiebreak) AS rank
    FROM scored
)
SELECT qid, unit_id, score, rank FROM ranked WHERE rank <= :cand ORDER BY qid, rank
"""


def _key_hash(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(value):.8g}" for value in values) + "]"


def _as_dict(value: Any) -> dict[str, float] | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return value if isinstance(value, dict) else None


def _chunk_rows(
    tenant: TenantContext,
    index_id: str,
    dimension: int,
    chunks: Sequence[tuple[ChunkDraft, list[float] | None]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把块草稿转为批量 INSERT 参数（块 + 倒排）；写入前统一校验向量维度。"""
    rows: list[dict[str, Any]] = []
    postings: list[dict[str, Any]] = []
    for draft, vector in chunks:
        if vector is not None and len(vector) != dimension:
            raise DimensionMismatch(f"写入向量 {len(vector)} 维与索引分表 {dimension} 维不一致")
        frequencies = term_frequencies(draft.text)
        rows.append(
            {
                "id": draft.chunk_id,
                "tid": tenant.tenant_id,
                "idx": index_id,
                "doc": draft.document_id,
                "ordinal": draft.ordinal,
                "text": draft.text,
                "heading": draft.source.heading_path,
                "page_no": draft.source.page_no,
                "char_start": draft.source.char_start,
                "char_end": draft.source.char_end,
                "bbox": json.dumps(draft.source.bbox) if draft.source.bbox else None,
                "embedding": _vector_literal(vector) if vector is not None else None,
                "level": draft.level,
                "parent_id": draft.parent_id,
                "token_count": sum(frequencies.values()),
            }
        )
        if draft.level == "parent":
            # 父块只做上下文，不参与匹配，因此不写倒排：既省空间，也避免
            # 父子两级把同一个词的文档频率抬高。
            continue
        for term, frequency in frequencies.items():
            postings.append(
                {
                    "tid": tenant.tenant_id,
                    "idx": index_id,
                    "doc": draft.document_id,
                    "chunk": draft.chunk_id,
                    "term": term,
                    "tf": frequency,
                }
            )
    return rows, postings


INSERT_CHUNKS_SQL = """
INSERT INTO {table}
    (id, tenant_id, index_version_id, document_id, ordinal, text,
     heading_path, page_no, char_start, char_end, bbox_json,
     embedding, level, parent_id, token_count)
    VALUES (:id, :tid, :idx, :doc, :ordinal, :text, :heading, :page_no,
            :char_start, :char_end, CAST(:bbox AS jsonb),
            CAST(:embedding AS vector), :level, :parent_id, :token_count)
    ON CONFLICT (id) DO NOTHING
"""

INSERT_POSTINGS_SQL = """
INSERT INTO chunk_postings (tenant_id, index_version_id, document_id, chunk_id, term, tf)
VALUES (:tid, :idx, :doc, :chunk, :term, :tf)
ON CONFLICT (index_version_id, term, chunk_id) DO UPDATE SET tf = EXCLUDED.tf
"""

REFRESH_INDEX_STATS_SQL = """
UPDATE index_versions AS iv
SET chunk_count = stats.total,
    unit_count = stats.units,
    avg_unit_tokens = stats.avg_tokens
FROM (
    SELECT COUNT(*) AS total,
           COUNT(*) FILTER (WHERE level <> 'child') AS units,
           COALESCE(AVG(token_count) FILTER (WHERE level <> 'child'), 1) AS avg_tokens
    FROM {table} WHERE index_version_id = :idx
) AS stats
WHERE iv.id = :idx
"""

# 内容代数：任何一次块写入都自增。缓存键带上它，文档更新后旧答案立即失效。
BUMP_CONTENT_EPOCH_SQL = """
UPDATE knowledge_bases AS kb
SET content_epoch = kb.content_epoch + 1
FROM index_versions AS iv
WHERE iv.id = :idx AND kb.id = iv.kb_id
"""

UNIT_SQL = """
SELECT c.id, c.text, c.level, c.document_id, d.filename,
       c.page_no, c.char_start, c.char_end, c.heading_path, c.bbox_json
FROM {table} AS c
JOIN documents AS d ON d.id = c.document_id
WHERE c.id IN ({ids})
"""


class PostgresStore:
    """实现 ``Store`` 端口；所有业务 SQL 集中在此文件。"""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._engine = create_async_engine(
            settings.database_url,
            pool_size=settings.db_pool_min,
            max_overflow=max(settings.db_pool_max - settings.db_pool_min, 1),
            pool_pre_ping=True,
        )
        self._sessions = async_sessionmaker(self._engine, expire_on_commit=False)
        self._iterative_scan: bool | None = None

    async def _configure_ann(self, session: AsyncSession, candidates: int) -> None:
        """按候选数抬高 HNSW 的 ``ef_search``，并在支持的版本上打开迭代扫描。

        为什么必须做：分表按「模型 + 维度」共享，HNSW 图里混着所有租户、所有索引版本的向量；
        ``WHERE index_version_id = ...`` 是**后过滤**，图越大、被过滤掉的邻居越多，
        返回的候选就越随机（实测同一评测集两次运行会差一个用例）。pgvector 0.8 的
        ``iterative_scan`` 就是为过滤查询设计的：扫描到凑够 LIMIT 为止。
        """
        ef_search = self._settings.hnsw_ef_search or min(max(candidates * 5, 100), 4096)
        await session.execute(
            text("SELECT set_config('hnsw.ef_search', :value, true)"),
            {"value": str(ef_search)},
        )
        if self._iterative_scan is None:
            self._iterative_scan = bool(
                (
                    await session.execute(
                        text("SELECT COUNT(*) FROM pg_settings WHERE name = 'hnsw.iterative_scan'")
                    )
                ).scalar_one()
            )
        if self._iterative_scan:
            # strict_order 而不是 relaxed_order：relaxed 会返回未按距离排序的邻居，
            # 后过滤 + LIMIT 时每次挑中的子集不同，评测结果就不可复现。
            await session.execute(
                text("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
            )

    @asynccontextmanager
    async def tenant_session(self, tenant: TenantContext) -> AsyncIterator[AsyncSession]:
        """事务内设置 app.tenant_id；FORCE RLS 让 owner 也不能绕过隔离。"""
        async with self._sessions() as session, session.begin():
            await session.execute(
                text("SELECT set_config('app.tenant_id', :tid, true)"),
                {"tid": tenant.tenant_id},
            )
            yield session

    async def ping(self) -> bool:
        async with self._engine.connect() as connection:
            result = await connection.execute(text("SELECT 1"))
            return result.scalar_one() == 1

    async def ensure_chunk_table(self, model: str, dimensions: int) -> str:
        """按模型 + 实际维度幂等建分表；并发用 advisory lock 串行化。"""
        if dimensions <= 0 or dimensions > 16000:
            raise ValueError(f"非法嵌入维度：{dimensions}")
        table = chunk_table_name(model, dimensions)
        if not CHUNK_TABLE_RE.match(table):
            raise ValueError(f"非法分表名：{table}")

        async with self._engine.begin() as connection:
            await connection.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:t))"), {"t": table}
            )
            await connection.execute(text(CHUNK_TABLE_DDL.format(table=table, dim=dimensions)))
            for statement in CHUNK_TABLE_UPGRADE_SQL:
                await connection.execute(text(statement.format(table=table)))
            await connection.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS {table}_scope_idx ON {table} "
                    "(tenant_id, index_version_id, ordinal)"
                )
            )
            await connection.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS {table}_leaf_idx ON {table} "
                    "(index_version_id, level)"
                )
            )
            await connection.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} "
                    "USING hnsw (embedding vector_cosine_ops) "
                    "WITH (m = 16, ef_construction = 64)"
                )
            )
            await connection.execute(text(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY"))
            await connection.execute(text(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY"))
            await connection.execute(text(f"DROP POLICY IF EXISTS tenant_isolation ON {table}"))
            await connection.execute(
                text(
                    f"CREATE POLICY tenant_isolation ON {table} USING "
                    "(tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)"
                )
            )
            await connection.execute(
                text(
                    "INSERT INTO chunk_tables (table_name, embedding_model, embedding_dim) "
                    "VALUES (:t, :m, :d) ON CONFLICT (table_name) DO NOTHING"
                ),
                {"t": table, "m": model, "d": dimensions},
            )
        return table

    async def _index_meta(self, tenant: TenantContext, index_id: str) -> tuple[str, int]:
        async with self.tenant_session(tenant) as session:
            row = (
                (
                    await session.execute(
                        text(
                            "SELECT chunk_table, embedding_dim FROM index_versions WHERE id = :id"
                        ),
                        {"id": index_id},
                    )
                )
                .mappings()
                .first()
            )
        if row is None:
            raise ValueError("索引版本不存在或不属于当前租户")
        table = str(row["chunk_table"])
        if not CHUNK_TABLE_RE.match(table):
            raise ValueError(f"索引版本指向非法分表名：{table}")
        return table, int(row["embedding_dim"])

    async def bootstrap(self, name: str, api_key: str) -> TenantContext:
        async with self._sessions() as session:
            tenant_id: Any = (
                await session.execute(
                    text(
                        "INSERT INTO tenants (name) VALUES (:name) "
                        "ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name RETURNING id"
                    ),
                    {"name": name},
                )
            ).scalar_one()
            await session.commit()
        context = TenantContext(tenant_id=str(tenant_id), key_label="bootstrap")
        async with self.tenant_session(context) as session:
            await session.execute(
                text(
                    "INSERT INTO api_keys (tenant_id, key_hash, label) "
                    "VALUES (:tid, :hash, :label) ON CONFLICT (key_hash) DO NOTHING"
                ),
                {"tid": context.tenant_id, "hash": _key_hash(api_key), "label": "bootstrap"},
            )
        return context

    async def resolve_api_key(self, raw_key: str) -> TenantContext | None:
        async with self._sessions() as session:
            row = (
                (
                    await session.execute(
                        text(
                            "SELECT tenant_id, label FROM api_keys "
                            "WHERE key_hash = :hash AND revoked_at IS NULL"
                        ),
                        {"hash": _key_hash(raw_key)},
                    )
                )
                .mappings()
                .first()
            )
        if row is None:
            return None
        return TenantContext(tenant_id=str(row["tenant_id"]), key_label=str(row["label"]))

    async def create_knowledge_base(self, tenant: TenantContext, name: str) -> str:
        async with self.tenant_session(tenant) as session:
            value: Any = (
                await session.execute(
                    text(
                        "INSERT INTO knowledge_bases (tenant_id, name) VALUES (:tid, :name) "
                        "ON CONFLICT (tenant_id, name) DO UPDATE SET name = EXCLUDED.name "
                        "RETURNING id"
                    ),
                    {"tid": tenant.tenant_id, "name": name},
                )
            ).scalar_one()
        return str(value)

    async def save_document(
        self,
        tenant: TenantContext,
        kb_id: str,
        filename: str,
        content: bytes,
        page_count: int,
    ) -> dict[str, Any]:
        """只落原件与**待发布**的文档行，不删任何旧数据。

        相同原件重传保留已有文件名，成功发布时才更新；已发布的文档仍为 ready。
        更新流程刻意拆成两步：``save_document``（新原件写 pending）→ 解析/嵌入 → ``publish``
        （一个事务里让旧版本让位、写新块、推进内容代数）。旧实现把「删旧」放在这里，
        结果是：新文件解析失败或模型超时，旧索引已经没了、新内容没就绪、内容代数还没动
        （缓存继续命中旧答案），历史证据里的 document_id 也回取不到原件。四件事一起发生。
        """
        digest = hashlib.sha256(content).hexdigest()
        params = {
            "tid": tenant.tenant_id,
            "kb": kb_id,
            "name": filename,
            "sha": digest,
            "content": content,
            "size": len(content),
            "pages": page_count,
        }
        async with self.tenant_session(tenant) as session:
            await session.execute(
                text(
                    "INSERT INTO document_blobs "
                    "(tenant_id, sha256, content, size_bytes) "
                    "VALUES (:tid, :sha, CAST(:content AS bytea), :size) "
                    "ON CONFLICT (tenant_id, sha256) DO UPDATE "
                    "SET content = EXCLUDED.content, size_bytes = EXCLUDED.size_bytes"
                ),
                params,
            )
            value: Any = (
                await session.execute(
                    text(
                        "INSERT INTO documents "
                        "(tenant_id, kb_id, filename, content_sha256, page_count, status) "
                        "VALUES (:tid, :kb, :name, :sha, :pages, 'pending') "
                        "ON CONFLICT (tenant_id, kb_id, content_sha256) DO UPDATE "
                        "SET page_count = EXCLUDED.page_count, "
                        "    status = CASE WHEN documents.status = 'ready' THEN 'ready' "
                        "                  ELSE 'pending' END "
                        "RETURNING id"
                    ),
                    params,
                )
            ).scalar_one()
        return {"document_id": str(value), "content_sha256": digest, "size_bytes": len(content)}

    async def get_document(self, tenant: TenantContext, document_id: str) -> dict[str, Any] | None:
        async with self.tenant_session(tenant) as session:
            row = (
                (
                    await session.execute(
                        text(
                            "SELECT id, filename, content_sha256, page_count FROM documents "
                            "WHERE id = :id"
                        ),
                        {"id": document_id},
                    )
                )
                .mappings()
                .first()
            )
        return dict(row) if row else None

    async def list_documents(self, tenant: TenantContext, kb_id: str) -> list[dict[str, Any]]:
        """列出可参与重建的文档（``status='ready'``）。

        ``pending``（正在解析嵌入）与 ``superseded``（已被同名新版本替换）都不该进重建：
        前者还没准备好，后者进来就会把过期内容重新写进新索引。
        """
        async with self.tenant_session(tenant) as session:
            rows = (
                (
                    await session.execute(
                        text(
                            "SELECT id, filename, content_sha256 FROM documents "
                            "WHERE kb_id = :kb AND status = 'ready' ORDER BY created_at, id"
                        ),
                        {"kb": kb_id},
                    )
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    async def get_document_bytes(self, tenant: TenantContext, sha256: str) -> bytes:
        async with self.tenant_session(tenant) as session:
            value: Any = (
                await session.execute(
                    text(
                        "SELECT content FROM document_blobs "
                        "WHERE tenant_id = :tid AND sha256 = :sha"
                    ),
                    {"tid": tenant.tenant_id, "sha": sha256},
                )
            ).scalar_one_or_none()
        if value is None:
            raise FileNotFoundError("原件不存在或不属于当前租户")
        return bytes(value)

    async def fail_document(self, tenant: TenantContext, document_id: str) -> None:
        """把准备阶段失败的 pending 文档标成 failed（不删行，便于排查与审计）。"""
        async with self.tenant_session(tenant) as session:
            await session.execute(
                text(
                    "UPDATE documents SET status = 'failed' WHERE id = :doc AND status = 'pending'"
                ),
                {"doc": document_id},
            )

    async def create_index_version(
        self, tenant: TenantContext, kb_id: str, embedding_model: str, dimensions: int
    ) -> str:
        table = await self.ensure_chunk_table(embedding_model, dimensions)
        async with self.tenant_session(tenant) as session:
            value: Any = (
                await session.execute(
                    text(
                        "INSERT INTO index_versions "
                        "(tenant_id, kb_id, embedding_model, embedding_dim, chunk_table, status) "
                        "VALUES (:tid, :kb, :model, :dim, :table, 'building') RETURNING id"
                    ),
                    {
                        "tid": tenant.tenant_id,
                        "kb": kb_id,
                        "model": embedding_model,
                        "dim": dimensions,
                        "table": table,
                    },
                )
            ).scalar_one()
        return str(value)

    async def active_index_version(
        self, tenant: TenantContext, kb_id: str
    ) -> dict[str, Any] | None:
        """返回知识库当前激活索引的模型/维度；增量写入前用它判断是否同一向量空间。"""
        async with self.tenant_session(tenant) as session:
            row = (
                (
                    await session.execute(
                        text(
                            "SELECT iv.id, iv.embedding_model, iv.embedding_dim, iv.chunk_table "
                            "FROM knowledge_bases kb "
                            "JOIN index_versions iv ON iv.id = kb.active_index_version_id "
                            "WHERE kb.id = :kb"
                        ),
                        {"kb": kb_id},
                    )
                )
                .mappings()
                .first()
            )
        return dict(row) if row else None

    async def cache_token(self, tenant: TenantContext, kb_id: str) -> str:
        """知识库内容指纹：``激活索引版本:内容代数``；空知识库返回空串（不缓存）。"""
        async with self.tenant_session(tenant) as session:
            row = (
                (
                    await session.execute(
                        text(
                            "SELECT active_index_version_id, content_epoch "
                            "FROM knowledge_bases WHERE id = :kb"
                        ),
                        {"kb": kb_id},
                    )
                )
                .mappings()
                .first()
            )
        if row is None or row["active_index_version_id"] is None:
            return ""
        return f"{row['active_index_version_id']}:{int(row['content_epoch'] or 0)}"

    async def replace_chunks(
        self,
        tenant: TenantContext,
        index_id: str,
        chunks: Sequence[tuple[ChunkDraft, list[float] | None]],
    ) -> int:
        """全量替换某个索引版本的块（新建版本时使用）。"""
        table, dimension = await self._index_meta(tenant, index_id)
        rows, postings = _chunk_rows(tenant, index_id, dimension, chunks)
        async with self.tenant_session(tenant) as session:
            await session.execute(
                text(f"DELETE FROM {table} WHERE index_version_id = :idx"), {"idx": index_id}
            )
            await session.execute(
                text("DELETE FROM chunk_postings WHERE index_version_id = :idx"),
                {"idx": index_id},
            )
            if rows:
                await session.execute(text(INSERT_CHUNKS_SQL.format(table=table)), rows)
            if postings:
                await session.execute(text(INSERT_POSTINGS_SQL), postings)
            await session.execute(
                text(REFRESH_INDEX_STATS_SQL.format(table=table)), {"idx": index_id}
            )
            await session.execute(text(BUMP_CONTENT_EPOCH_SQL), {"idx": index_id})
        return len(rows)

    async def publish_document_chunks(
        self,
        tenant: TenantContext,
        index_id: str,
        document_id: str,
        filename: str,
        chunks: Sequence[tuple[ChunkDraft, list[float] | None]],
    ) -> int:
        """单文档的原子发布：旧同名版本让位 + 新块写入 + 内容代数推进，全在一个事务里。

        失败只会回滚到「旧版本继续服务」，不会出现「旧的删了、新的没进来」。
        同一知识库的发布事务串行化，因为改名可能同时涉及两个文件名。
        """
        table, dimension = await self._index_meta(tenant, index_id)
        kb_id = await self._index_kb(tenant, index_id)
        rows, postings = _chunk_rows(tenant, index_id, dimension, chunks)
        async with self.tenant_session(tenant) as session:
            await self._lock_publication(session, tenant, kb_id)
            await self._supersede_same_name(session, table, kb_id, filename, document_id)
            await self._write_document_chunks(session, table, rows, postings, document_id)
            await session.execute(
                text("UPDATE documents SET status = 'ready', filename = :name WHERE id = :new"),
                {"new": document_id, "name": filename},
            )
            await session.execute(
                text(REFRESH_INDEX_STATS_SQL.format(table=table)), {"idx": index_id}
            )
            await session.execute(text(BUMP_CONTENT_EPOCH_SQL), {"idx": index_id})
            total: Any = (
                await session.execute(
                    text("SELECT chunk_count FROM index_versions WHERE id = :idx"),
                    {"idx": index_id},
                )
            ).scalar_one()
        return int(total)

    async def _index_kb(self, tenant: TenantContext, index_id: str) -> str:
        async with self.tenant_session(tenant) as session:
            value: Any = (
                await session.execute(
                    text("SELECT kb_id FROM index_versions WHERE id = :id"), {"id": index_id}
                )
            ).scalar_one_or_none()
        if value is None:
            raise ValueError("索引版本不存在或不属于当前租户")
        return str(value)

    @staticmethod
    async def _lock_publication(session: AsyncSession, tenant: TenantContext, kb_id: str) -> None:
        await session.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
            {"scope": f"publish:{tenant.tenant_id}:{kb_id}"},
        )

    @staticmethod
    async def _supersede_same_name(
        session: AsyncSession, table: str, kb_id: str, filename: str, document_id: str
    ) -> list[str]:
        """把同名旧版本降级为 ``superseded`` 并删掉它的块与倒排。

        只降级、不删行：历史 ``runs.evidence[].source.document_id`` 还要能回取原件，
        删了行等于把已经出过的答案变成不可复核。
        """
        stale_rows: list[Any] = list(
            (
                await session.execute(
                    text(
                        "SELECT id FROM documents WHERE kb_id = :kb AND filename = :name "
                        "AND id <> :new AND status = 'ready'"
                    ),
                    {"kb": kb_id, "name": filename, "new": document_id},
                )
            )
            .scalars()
            .all()
        )
        stale_ids = [str(value) for value in stale_rows]
        for old_id in stale_ids:
            await session.execute(
                text("UPDATE documents SET status = 'superseded' WHERE id = :old"), {"old": old_id}
            )
            await session.execute(
                text(f"DELETE FROM {table} WHERE document_id = :doc"), {"doc": old_id}
            )
            await session.execute(
                text("DELETE FROM chunk_postings WHERE document_id = :doc"), {"doc": old_id}
            )
        return stale_ids

    @staticmethod
    async def _write_document_chunks(
        session: AsyncSession,
        table: str,
        rows: Sequence[dict[str, Any]],
        postings: Sequence[dict[str, Any]],
        document_id: str,
    ) -> None:
        await session.execute(
            text(f"DELETE FROM {table} WHERE document_id = :doc"), {"doc": document_id}
        )
        await session.execute(
            text("DELETE FROM chunk_postings WHERE document_id = :doc"), {"doc": document_id}
        )
        if rows:
            await session.execute(text(INSERT_CHUNKS_SQL.format(table=table)), rows)
        if postings:
            await session.execute(text(INSERT_POSTINGS_SQL), postings)

    async def activate_index(
        self,
        tenant: TenantContext,
        index_id: str,
        kb_id: str,
        *,
        promote_document_id: str | None = None,
        filename: str = "",
    ) -> None:
        table, _ = await self._index_meta(tenant, index_id)
        async with self.tenant_session(tenant) as session:
            await self._lock_publication(session, tenant, kb_id)
            count: Any = (
                await session.execute(
                    text(f"SELECT COUNT(*) FROM {table} WHERE index_version_id = :idx"),
                    {"idx": index_id},
                )
            ).scalar_one()
            if not count:
                raise ValueError("索引版本没有块，拒绝激活")
            await session.execute(
                text(
                    "UPDATE index_versions SET status = 'inactive' "
                    "WHERE kb_id = :kb AND status = 'active' AND id <> :idx"
                ),
                {"kb": kb_id, "idx": index_id},
            )
            await session.execute(
                text(
                    "UPDATE index_versions SET status = 'active', activated_at = now() "
                    "WHERE id = :idx"
                ),
                {"idx": index_id},
            )
            await session.execute(
                text(
                    "UPDATE knowledge_bases "
                    "SET active_index_version_id = :idx, content_epoch = content_epoch + 1 "
                    "WHERE id = :kb"
                ),
                {"idx": index_id, "kb": kb_id},
            )
            # 激活与文档晋升必须同事务：否则「新索引已生效、本次文档还是 pending」
            # 会让这份文档在下次重建时被漏掉；旧同名版本也必须在这时让位。
            if promote_document_id:
                await self._supersede_same_name(
                    session, table, kb_id, filename, promote_document_id
                )
                await session.execute(
                    text(
                        "UPDATE documents SET status = 'ready', "
                        "filename = COALESCE(NULLIF(:name, ''), filename) WHERE id = :new"
                    ),
                    {"new": promote_document_id, "name": filename},
                )
            # 旧版本保留短期以便回滚；动态分表的外键 ON DELETE CASCADE 会一起清掉旧块。
            await session.execute(
                text(
                    "DELETE FROM index_versions WHERE kb_id = :kb AND status = 'inactive' "
                    "AND activated_at < now() - interval '7 days'"
                ),
                {"kb": kb_id},
            )

    async def hybrid_search(
        self,
        tenant: TenantContext,
        kb_id: str,
        queries: Sequence[QuerySpec],
        options: SearchOptions,
    ) -> list[Evidence]:
        """两路召回（dense + BM25）→ 应用层加权 RRF → 取回单元上下文。

        多查询（改写/子问题）在这里是一次 SQL 里的一批 ``VALUES``，不是 N 次往返；
        每个查询各自排名后再融合，避免长查询靠词多压过短查询。
        """
        if not queries:
            return []
        async with self.tenant_session(tenant) as session:
            meta = (
                (
                    await session.execute(
                        text(
                            "SELECT iv.id AS index_id, iv.chunk_table, iv.embedding_dim, "
                            "iv.embedding_model, iv.unit_count, iv.avg_unit_tokens "
                            "FROM knowledge_bases kb "
                            "JOIN index_versions iv ON iv.id = kb.active_index_version_id "
                            "WHERE kb.id = :kb"
                        ),
                        {"kb": kb_id},
                    )
                )
                .mappings()
                .first()
            )
            if meta is None:
                return []
            table = str(meta["chunk_table"])
            dimension = int(meta["embedding_dim"])
            if not CHUNK_TABLE_RE.match(table):
                raise ValueError(f"非法分表名：{table}")
            # 先比模型身份，再比维度：同维不同模型的向量根本不可比，先报维度会误导排查。
            active_model = str(meta["embedding_model"] or "")
            if options.embedding_model and active_model != options.embedding_model:
                raise ModelIdentityMismatch(
                    f"当前嵌入模型 {options.embedding_model} 与激活索引的 {active_model} 不一致"
                    "（维度相同也不行）：向量空间不可比，门控阈值会失准。"
                    "请切回该索引的模型，或用当前模型重建索引"
                )
            for spec in queries:
                if len(spec.vector) != dimension:
                    raise DimensionMismatch(
                        f"查询向量 {len(spec.vector)} 维与激活索引 {dimension} 维不一致："
                        "请把服务切回该索引的嵌入模型，或用当前模型重建索引（会自动落到新分表）"
                    )
            index_id = str(meta["index_id"])
            candidates = max(options.candidates_per_channel, options.top_k)
            await self._configure_ann(session, candidates)
            dense_rows = await self._dense_rows(session, table, index_id, queries, candidates)
            lexical_rows = await self._bm25_rows(
                session,
                table,
                index_id,
                queries,
                candidates,
                total_units=int(meta["unit_count"] or 0),
                avg_unit_tokens=float(meta["avg_unit_tokens"] or 1.0),
                k1=options.bm25_k1,
                b=options.bm25_b,
            )
            ranked_ids = self._fuse(dense_rows, lexical_rows, options)
            if not ranked_ids:
                return []
            selected = ranked_ids[: options.top_k]
            units = await self._units(session, table, [unit_id for unit_id, _ in selected])

        scores = {
            "dense": self._best_scores(dense_rows),
            "lexical": self._best_scores(lexical_rows),
        }
        channels: dict[str, list[str]] = {}
        for channel, rows in (("dense", dense_rows), ("lexical", lexical_rows)):
            for _qid, unit_id, _score, _rank in rows:
                label = "bm25" if channel == "lexical" else channel
                if label not in channels.setdefault(unit_id, []):
                    channels[unit_id].append(label)

        evidence: list[Evidence] = []
        for unit_id, fused in selected:
            row = units.get(unit_id)
            if row is None:
                continue
            source = SourceRef(
                document_id=str(row["document_id"]),
                filename=str(row["filename"]),
                page_no=row["page_no"],
                char_start=int(row["char_start"] or 0),
                char_end=int(row["char_end"] or 0),
                heading_path=str(row["heading_path"] or ""),
                bbox=_as_dict(row["bbox_json"]),
            )
            evidence.append(
                Evidence(
                    citation_id=f"S{len(evidence) + 1}",
                    chunk_id=unit_id,
                    text=str(row["text"]),
                    source=source,
                    dense_score=float(scores["dense"].get(unit_id, 0.0)),
                    lexical_score=float(scores["lexical"].get(unit_id, 0.0)),
                    fused_score=float(fused),
                    channels=tuple(channels.get(unit_id, ())),
                    level=str(row["level"] or "flat"),
                )
            )
        return evidence

    @staticmethod
    def _best_scores(rows: Sequence[tuple[int, str, float, int]]) -> dict[str, float]:
        """同一单元被多个查询/多条子块命中时，取最高分作为该通道的代表分。"""
        best: dict[str, float] = {}
        for _qid, unit_id, score, _rank in rows:
            best[unit_id] = max(best.get(unit_id, float("-inf")), float(score))
        return best

    @staticmethod
    def _fuse(
        dense_rows: Sequence[tuple[int, str, float, int]],
        lexical_rows: Sequence[tuple[int, str, float, int]],
        options: SearchOptions,
    ) -> list[tuple[str, float]]:
        rankings: dict[str, list[str]] = {}
        for channel, rows in (("dense", dense_rows), ("lexical", lexical_rows)):
            for qid, unit_id, _score, _rank in rows:
                rankings.setdefault(f"{channel}:{qid}", []).append(unit_id)
        return reciprocal_rank_fusion(
            rankings,
            rrf_k=options.rrf_k,
            weights={"dense": options.weight_dense, "lexical": options.weight_lexical},
        )

    async def _dense_rows(
        self,
        session: AsyncSession,
        table: str,
        index_id: str,
        queries: Sequence[QuerySpec],
        candidates: int,
    ) -> list[tuple[int, str, float, int]]:
        values = ", ".join(
            f"(CAST(:dense_q{i} AS int), CAST(:dense_v{i} AS vector))" for i in range(len(queries))
        )
        params: dict[str, Any] = {"idx": index_id, "cand": candidates}
        for position, spec in enumerate(queries):
            params[f"dense_q{position}"] = position
            params[f"dense_v{position}"] = _vector_literal(spec.vector)
        rows = (
            (await session.execute(text(DENSE_SQL.format(table=table, values=values)), params))
            .mappings()
            .all()
        )
        return [
            (int(row["qid"]), str(row["unit_id"]), float(row["score"]), int(row["rank"]))
            for row in rows
        ]

    async def _bm25_rows(
        self,
        session: AsyncSession,
        table: str,
        index_id: str,
        queries: Sequence[QuerySpec],
        candidates: int,
        *,
        total_units: int,
        avg_unit_tokens: float,
        k1: float,
        b: float,
    ) -> list[tuple[int, str, float, int]]:
        pairs: list[tuple[int, str]] = []
        seen: set[tuple[int, str]] = set()
        for position, spec in enumerate(queries):
            for term in dict.fromkeys(tokenize(spec.text)):
                if (position, term) in seen:
                    continue
                seen.add((position, term))
                pairs.append((position, term))
        if not pairs or total_units <= 0:
            return []
        values = ", ".join(
            f"(CAST(:bq{i} AS int), CAST(:bt{i} AS text))" for i in range(len(pairs))
        )
        terms = ", ".join(f"CAST(:bt{i} AS text)" for i in range(len(pairs)))
        params: dict[str, Any] = {
            "idx": index_id,
            "cand": candidates,
            "total_units": total_units,
            "avgdl": max(avg_unit_tokens, 1.0),
            "k1": k1,
            "b": b,
        }
        for position, (qid, term) in enumerate(pairs):
            params[f"bq{position}"] = qid
            params[f"bt{position}"] = term
        rows = (
            (
                await session.execute(
                    text(BM25_SQL.format(table=table, values=values, terms=terms)), params
                )
            )
            .mappings()
            .all()
        )
        return [
            (int(row["qid"]), str(row["unit_id"]), float(row["score"]), int(row["rank"]))
            for row in rows
        ]

    async def _units(
        self, session: AsyncSession, table: str, unit_ids: Sequence[str]
    ) -> dict[str, Any]:
        if not unit_ids:
            return {}
        placeholders = ", ".join(f":u{i}" for i in range(len(unit_ids)))
        params = {f"u{i}": value for i, value in enumerate(unit_ids)}
        rows = (
            (await session.execute(text(UNIT_SQL.format(table=table, ids=placeholders)), params))
            .mappings()
            .all()
        )
        return {str(row["id"]): row for row in rows}

    async def save_run(self, tenant: TenantContext, record: RunRecord) -> str:
        async with self.tenant_session(tenant) as session:
            value: Any = (
                await session.execute(
                    text(
                        "INSERT INTO runs "
                        "(tenant_id, kb_id, question, route, answer, citations_json, "
                        " evidence_json, failure_type, reason, trace_id, latency_ms, usage_json) "
                        "VALUES (:tid, :kb, :q, :route, :answer, CAST(:cites AS jsonb), "
                        " CAST(:evidence AS jsonb), :ftype, :reason, :trace, :latency, "
                        " CAST(:usage AS jsonb)) RETURNING id"
                    ),
                    {
                        "tid": tenant.tenant_id,
                        "kb": record.kb_id,
                        "q": record.question,
                        "route": record.route,
                        "answer": record.answer,
                        "cites": json.dumps(record.citations, ensure_ascii=False),
                        "evidence": json.dumps(record.evidence, ensure_ascii=False),
                        "ftype": record.failure_type,
                        "reason": record.reason,
                        "trace": record.trace_id,
                        "latency": record.latency_ms,
                        "usage": json.dumps(record.usage, ensure_ascii=False),
                    },
                )
            ).scalar_one()
        return str(value)

    async def get_run(self, tenant: TenantContext, run_id: str) -> dict[str, Any] | None:
        async with self.tenant_session(tenant) as session:
            row = (
                (await session.execute(text("SELECT * FROM runs WHERE id = :id"), {"id": run_id}))
                .mappings()
                .first()
            )
        return dict(row) if row else None

    async def audit(
        self,
        tenant: TenantContext,
        actor: str,
        action: str,
        resource: str,
        trace_id: str,
    ) -> None:
        async with self.tenant_session(tenant) as session:
            await session.execute(
                text(
                    "INSERT INTO audit_log (tenant_id, actor, action, resource, trace_id) "
                    "VALUES (:tid, :actor, :action, :resource, :trace)"
                ),
                {
                    "tid": tenant.tenant_id,
                    "actor": actor,
                    "action": action,
                    "resource": resource,
                    "trace": trace_id,
                },
            )

    async def aclose(self) -> None:
        await self._engine.dispose()
