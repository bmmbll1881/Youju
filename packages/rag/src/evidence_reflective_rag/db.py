import json
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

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
    embedding_dim INTEGER NOT NULL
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
    evidence_chunk_ids_json TEXT NOT NULL,
    verifier_issue_ids_json TEXT NOT NULL,
    suggested_strategy TEXT,
    confidence REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_failure_report_history_run
    ON failure_report_history(run_id, created_at);

CREATE INDEX IF NOT EXISTS idx_documents_kb ON documents(knowledge_base_id);

CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

CREATE INDEX IF NOT EXISTS idx_chunks_index ON chunks(index_version_id);

CREATE INDEX IF NOT EXISTS idx_failure_reports_type ON failure_reports(failure_type, created_at);
"""


class _ClosingConnection(sqlite3.Connection):
    """SQLite context managers commit/rollback but do not close by default."""

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


class Database:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "evidence_reflective_rag.sqlite3"
        self._lock = threading.Lock()
        self._initialized = False

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.db_path,
            timeout=30,
            factory=_ClosingConnection,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def initialize(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with self.connect() as connection:
                connection.executescript(SCHEMA)
            self._initialized = True

    def execute(self, sql: str, params: Iterable[Any] = ()) -> None:
        self.initialize()
        with self.connect() as connection:
            connection.execute(sql, tuple(params))

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        self.initialize()
        with self.connect() as connection:
            connection.executemany(sql, rows)

    def fetch_one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        self.initialize()
        with self.connect() as connection:
            return connection.execute(sql, tuple(params)).fetchone()

    def fetch_all(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        self.initialize()
        with self.connect() as connection:
            return list(connection.execute(sql, tuple(params)).fetchall())

    def transaction(self) -> sqlite3.Connection:
        self.initialize()
        connection = self.connect()
        connection.execute("BEGIN IMMEDIATE")
        return connection

    @staticmethod
    def dumps(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))

    @staticmethod
    def loads(value: str | None) -> Any:
        return json.loads(value) if value else None
