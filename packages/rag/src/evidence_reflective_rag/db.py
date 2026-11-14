"""SQLite 数据访问层：线程本地连接复用 + 版本化迁移 + 覆盖索引。

解决问题（面试知识点）
----------------------
- **连接复用**：改造前 CRUD 每次都新建并关闭连接（一次问答开关十余次）。改为
  ``threading.local()`` 持有长连接，``connection()`` 只做 commit/rollback 不 close；
  WAL 模式下多读单写，``transaction()`` 仍用 ``BEGIN IMMEDIATE`` 让写者串行化。
- **版本化迁移**：``schema_migrations`` 记录每个版本的 ``applied_at``，每个版本只执行一次
  且幂等；把旧 ``_COLUMN_MIGRATIONS`` 纳入 v1，新增覆盖索引纳入 v2。
- **覆盖索引**：``trace_events(run_id, stage)`` / ``runs(kb, created_at)`` /
  ``index_versions(kb, status, created_at)`` 支撑按阶段过滤与时间排序列表查询（B+ 树）。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from .ids import utc_now

SCHEMA = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS knowledge_bases (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    active_index_version_id TEXT
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    object_path TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS index_versions (
    id TEXT PRIMARY KEY,
    knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    config_json TEXT NOT NULL,
    document_manifest_json TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    activated_at TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    index_version_id TEXT NOT NULL REFERENCES index_versions(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    contextual_text TEXT NOT NULL,
    source_json TEXT NOT NULL,
    embedding TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    -- flat：普通块；parent：父子分块里的父块（给上下文）；child：检索单元
    level TEXT NOT NULL DEFAULT 'flat',
    -- 子块指向父块（同版本内）；父块/普通块为 NULL
    parent_id TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    status TEXT NOT NULL,
    route TEXT,
    answer TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS trace_events (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    sequence INTEGER NOT NULL,
    stage TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(run_id, sequence)
);

CREATE TABLE IF NOT EXISTS failure_reports (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE REFERENCES runs(id) ON DELETE CASCADE,
    failure_type TEXT NOT NULL CHECK (failure_type IN ('ambiguous_question','evidence_absent','insufficient_coverage','retrieval_miss','citation_mismatch','unsupported_claim','numeric_mismatch','temporal_mismatch')),
    root_cause TEXT NOT NULL,
    detail TEXT,
    evidence_chunk_ids_json TEXT NOT NULL,
    verifier_issue_ids_json TEXT NOT NULL,
    suggested_strategy TEXT,
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS failure_report_history (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    failure_type TEXT NOT NULL,
    root_cause TEXT NOT NULL,
    detail TEXT,
    evidence_chunk_ids_json TEXT NOT NULL,
    verifier_issue_ids_json TEXT NOT NULL,
    suggested_strategy TEXT,
    confidence REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_failure_report_history_run
    ON failure_report_history(run_id, created_at);

CREATE INDEX IF NOT EXISTS idx_documents_kb ON documents(knowledge_base_id);

CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

CREATE INDEX IF NOT EXISTS idx_chunks_index ON chunks(index_version_id);

CREATE INDEX IF NOT EXISTS idx_failure_reports_type ON failure_reports(failure_type, created_at);
"""


class _ClosingConnection(sqlite3.Connection):
    """供 ``connect()`` / ``transaction()`` 使用的连接：退出上下文即 close。

    保留给公开 ``connect()`` 与独立事务使用（测试断言 ``connect()`` 会关闭句柄）；
    内部 CRUD 路径改用 ``connection()`` 的线程本地长连接，不走这里。
    """

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


#: 轻量迁移：给**已存在**的库补齐后加的列（纳入版本 v1）。
_COLUMN_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("failure_reports", "detail TEXT"),
    ("failure_report_history", "detail TEXT"),
)


def _migrate_v1(connection: sqlite3.Connection) -> None:
    """v1：给已建好但缺列的表补列（幂等，CREATE TABLE IF NOT EXISTS 不改旧表）。"""
    for table, column in _COLUMN_MIGRATIONS:
        info = connection.execute(f"PRAGMA table_info({table})").fetchall()
        if not info:
            continue
        names = {row["name"] for row in info}
        if column.split()[0] not in names:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column}")


def _migrate_v2(connection: sqlite3.Connection) -> None:
    """v2：新增覆盖索引，支撑阶段过滤与时间排序列表（B+ 树，避免全表扫描）。

    用逐条 ``execute`` 而非 ``executescript``：后者会隐式提交当前事务，破坏迁移的
    原子边界（知识点：executescript 的隐式 COMMIT 语义）。
    """
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_trace_events_run_stage ON trace_events(run_id, stage)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_runs_kb_created ON runs(knowledge_base_id, created_at)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_index_versions_kb_status_created "
        "ON index_versions(knowledge_base_id, status, created_at)"
    )


def _migrate_v3(connection: sqlite3.Connection) -> None:
    """v3：chunks 增加 ``level`` / ``parent_id``，支撑父子分块（small-to-big）。

    知识点：**加列式迁移要能重复执行**。``ALTER TABLE ADD COLUMN`` 不幂等，
    因此先查 ``PRAGMA table_info`` 再决定是否加；索引用 ``IF NOT EXISTS``。
    同时补 ``(index_version_id, level)`` 覆盖索引：检索只按 level 取某一级，
    这条索引让「取某版本的全部子块」不必扫全表。
    """
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(chunks)").fetchall()}
    if "level" not in columns:
        connection.execute("ALTER TABLE chunks ADD COLUMN level TEXT NOT NULL DEFAULT 'flat'")
    if "parent_id" not in columns:
        connection.execute("ALTER TABLE chunks ADD COLUMN parent_id TEXT")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_chunks_version_level "
        "ON chunks(index_version_id, level, ordinal)"
    )


#: (版本, 描述, 迁移函数)：按顺序执行，每个版本只在 schema_migrations 里登记一次。
_MIGRATIONS: tuple[tuple[int, str, Any], ...] = (
    (1, "补齐 failure_reports/failure_report_history 的 detail 列", _migrate_v1),
    (2, "新增 trace_events/runs/index_versions 覆盖索引", _migrate_v2),
    (3, "chunks 增加 level/parent_id（父子分块）与 (version, level) 索引", _migrate_v3),
)


class Database:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "evidence_reflective_rag.sqlite3"
        self._lock = threading.Lock()
        self._initialized = False
        # 知识点：threading.local() 让每个线程持有自己的长连接（SQLite 连接不跨线程共享）；
        # _all_connections 由主线程统一登记，供 close_all() 在 lifespan 关闭时回收。
        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._all_connections: list[sqlite3.Connection] = []

    def connect(self) -> sqlite3.Connection:
        """公开方法：返回一个退出上下文即关闭的连接（保持历史行为/测试契约）。"""
        connection = sqlite3.connect(
            self.db_path,
            timeout=30,
            factory=_ClosingConnection,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _thread_connection(self) -> sqlite3.Connection:
        """惰性创建并复用当前线程的长连接（普通 Connection，不自动 close）。"""
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(self.db_path, timeout=30)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 30000")
            self._local.connection = connection
            with self._conn_lock:
                self._all_connections.append(connection)
        return connection

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """内部 CRUD 上下文：复用长连接，只 commit/rollback，不 close。"""
        self.initialize()
        connection = self._thread_connection()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    def initialize(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with self.connect() as connection:
                connection.executescript(SCHEMA)
                self._apply_versioned_migrations(connection)
            self._initialized = True

    @staticmethod
    def _apply_versioned_migrations(connection: sqlite3.Connection) -> None:
        """按顺序执行未登记过的迁移版本，并记录 applied_at（幂等）。"""
        for version, description, migrate in _MIGRATIONS:
            applied = connection.execute(
                "SELECT 1 FROM schema_migrations WHERE version=?", (version,)
            ).fetchone()
            if applied:
                continue
            migrate(connection)
            connection.execute(
                "INSERT INTO schema_migrations(version, description, applied_at) VALUES (?,?,?)",
                (version, description, utc_now().isoformat()),
            )

    def execute(self, sql: str, params: Iterable[Any] = ()) -> None:
        with self.connection() as connection:
            connection.execute(sql, tuple(params))

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        with self.connection() as connection:
            # sqlite3 的 stub 要求行是 Sequence/Mapping；生成器逐行转 tuple，
            # 不物化整批数据，保持建索引时的内存占用不变。
            connection.executemany(sql, (tuple(row) for row in rows))

    def fetch_one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        with self.connection() as connection:
            return connection.execute(sql, tuple(params)).fetchone()

    def fetch_all(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self.connection() as connection:
            return list(connection.execute(sql, tuple(params)).fetchall())

    def transaction(self) -> sqlite3.Connection:
        """独立事务：``BEGIN IMMEDIATE`` 立即取写锁，让并发写者串行化（WAL）。"""
        self.initialize()
        connection = self.connect()
        connection.execute("BEGIN IMMEDIATE")
        return connection

    def close_all(self) -> None:
        """关闭所有线程本地长连接（lifespan finally 调用；可安全重复调用）。"""
        with self._conn_lock:
            for connection in self._all_connections:
                try:
                    connection.close()
                except sqlite3.ProgrammingError:
                    pass
            self._all_connections.clear()
        if hasattr(self._local, "connection"):
            del self._local.connection

    def __del__(self) -> None:  # pragma: no cover - GC 兜底，避免临时库句柄常驻
        # 知识点：解释器退出期部分属性可能已被回收，用 suppress 静默兜底，
        # 避免除零/属性错误掩盖真正的关闭逻辑（也规避 try-except-pass 的坏味道）。
        with suppress(Exception):
            self.close_all()

    @staticmethod
    def dumps(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))

    @staticmethod
    def loads(value: str | None) -> Any:
        return json.loads(value) if value else None
