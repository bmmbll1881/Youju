"""长期记忆：跨会话 / 跨任务的可写入、可检索、可失效的记忆层。

解决什么问题
------------
``budget.StepBudget`` 只保存「当前会话的原始对话历史」，有 TTL（默认 1 小时）且按会话键隔离。
它解决的是「接着上一句说」，解决不了三类真实需求：

* **跨会话复用**：上周定下的口径、用户偏好、反复出现的业务约束，新会话里全丢；
* **跨任务隔离**：同一会话里并行的两个子任务互不污染，需要一个更细的维度；
* **可控失效**：临时结论要过期消失，稳定结论要长期保留，旧结论要能被新结论覆盖。

为什么这样设计
--------------
* **知识点：作用域（scope）+ 属主（owner）二维隔离**。每条记忆有 ``scope``
  （``session`` / ``task`` / ``user``）与 ``owner_id``，检索时必须显式给出会话/任务标识，
  未命中的作用域不会被带出来——这比「一张表 + WHERE 字符串拼接」更难写错，也天然支持
  多进程共享（scope 与 owner 都是数据，不是 Python 对象状态）。
* **知识点：可插拔存储 + 门面**。``MemoryStore`` 定义最小接口，内存后端零依赖（默认，
  本地部署即可用），SQLite 后端跨重启保留。上层 ``LongTermMemory`` 只依赖接口，
  换后端不改业务代码（依赖倒置）。
* **知识点：检索打分是「词法相关性 + 重要度 + 时间衰减」的加权融合**。中文没有空格，
  用 **CJK 二元组（bigram）** 做免词典切分；相关性用 saturating TF × IDF 压到 0~1；
  再叠加重要度与半衰期衰减，避免「三个月前的高频词」压过「昨天的重要结论」。
* **知识点：upsert-by-key 做结论覆盖**。同一 ``(scope, owner, key)`` 只保留一条，
  重复写入即更新——记忆「越写越乱」的根因往往是没有幂等键。
* **知识点：惰性过期 + 容量上限**。读路径顺手淘汰过期项，写路径按最近访问淘汰最旧项；
  不做后台清理线程，避免锁竞争与线程生命周期管理。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import unicodedata
import uuid
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol

from text_react_agent import config as config_module
from text_react_agent.errors import MemoryNotFound, MemoryStoreError
from text_react_agent.logger import log_event

#: 记忆作用域：会话内 / 任务内 / 用户级（跨会话跨任务）。
MemoryScope = Literal["session", "task", "user"]
SCOPES: tuple[str, ...] = ("session", "task", "user")

#: 检索融合权重（和为 1.0）。集中成常量，便于调参与面试讲解。
WEIGHT_RELEVANCE = 0.5
WEIGHT_COVERAGE = 0.2
WEIGHT_IMPORTANCE = 0.2
WEIGHT_RECENCY = 0.1

#: 时间衰减半衰期：默认 7 天，7 天前的记忆时间分衰减一半。
DEFAULT_HALF_LIFE_SECONDS = 7 * 24 * 3600

#: saturating TF 的饱和参数（BM25 的 k1 同源思路：词频收益递减）。
_TF_SATURATION = 1.2

_ASCII_WORD = re.compile(r"[a-z0-9_]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_WS = re.compile(r"\s+")

#: SQLite 后端默认库文件（工作区根的 data/ 下，与会话库区分开）。
DEFAULT_SQLITE_PATH = Path(__file__).resolve().parents[4] / "data" / "agent_memory.sqlite3"


def tokenize(text: str) -> list[str]:
    """把文本切成检索词：ASCII 单词 + 中文二元组。

    知识点：**免词典的中文切分**。中文词之间没有空格，用二元组（滑动窗口长度 2）
    近似切分——召回足够、实现零依赖，代价是索引项变多（空间换召回率）。
    单字成词（如「锁」）单独保留，否则短查询会全部落空。
    """
    lowered = unicodedata.normalize("NFKC", text or "").lower()
    tokens = _ASCII_WORD.findall(lowered)
    for run in _CJK_RUN.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


def _stable_hash(text: str) -> str:
    """短稳定哈希，用于给「同一任务」生成幂等 key。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """一条记忆。

    Attributes:
        id: 唯一 id（写入时生成）
        scope: ``session`` / ``task`` / ``user``
        owner_id: 属主（会话 id / 任务 id / 用户 id），隔离的关键
        content: 记忆正文（写入前应已清洗）
        tags: 标签，检索时可做硬过滤
        importance: 0~1 重要度，参与打分
        key: 幂等键；(scope, owner_id, key) 唯一，重复写入即覆盖
        created_at / updated_at: 墙钟时间（epoch 秒），跨进程可比
        expires_at: 绝对过期时间；``None`` 表示不过期
        access_count / last_accessed_at: 命中统计，供容量淘汰与观测
        metadata: 附加字段（来源 run id、知识库名等）
    """

    id: str
    scope: str
    owner_id: str
    content: str
    tags: tuple[str, ...] = ()
    importance: float = 0.5
    key: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0
    expires_at: float | None = None
    access_count: int = 0
    last_accessed_at: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and self.expires_at <= now

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "scope": self.scope,
            "owner_id": self.owner_id,
            "content": self.content,
            "tags": list(self.tags),
            "importance": self.importance,
            "key": self.key,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "expires_at": self.expires_at,
            "access_count": self.access_count,
            "last_accessed_at": self.last_accessed_at,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class MemoryHit:
    """一条检索结果：记忆本体 + 分数 + 命中的词（便于解释「为什么召回它」）。"""

    record: MemoryRecord
    score: float
    matched_terms: tuple[str, ...] = ()

    @property
    def content(self) -> str:
        return self.record.content

    def to_dict(self) -> dict[str, Any]:
        return {
            "record": self.record.to_dict(),
            "score": round(self.score, 6),
            "matched_terms": list(self.matched_terms),
        }


# ---------------------------------------------------------------- 存储接口


class MemoryStore(Protocol):
    """记忆存储的最小接口（依赖倒置：上层只认这五个方法）。"""

    def upsert(self, record: MemoryRecord) -> MemoryRecord: ...

    def get(self, memory_id: str) -> MemoryRecord | None: ...

    def delete(self, memory_id: str) -> bool: ...

    def list(
        self,
        *,
        scope: str | None = None,
        owner_id: str | None = None,
        include_expired: bool = False,
        now: float | None = None,
        limit: int | None = None,
    ) -> list[MemoryRecord]: ...

    def purge_expired(self, now: float | None = None) -> int: ...

    def touch(self, memory_id: str, now: float) -> None: ...

    def stats(self, now: float | None = None) -> dict[str, Any]: ...

    def close(self) -> None: ...


class SqliteMemoryStore:
    """SQLite 记忆存储：跨重启保留，单文件零运维。

    知识点：
    * **WAL + 显式索引**：``PRAGMA journal_mode=WAL`` 让读写不互斥；
      ``(scope, owner_id)`` 索引支撑维度过滤，``(expires_at)`` 索引支撑过期清理，
      ``(scope, owner_id, key)`` 唯一索引把 upsert-by-key 交给数据库保证。
    * **PRAGMA user_version 做版本化迁移**：比自建 ``schema_migrations`` 表更轻，
      足够支撑「加列/加索引」这类向前迁移。
    * 连接只在单线程内复用并加锁（``check_same_thread=False`` + ``RLock``）：
      记忆写入是低频路径，串行化的代价远小于连接池复杂度。
    """

    SCHEMA_VERSION = 1

    def __init__(
        self, db_path: Path | str, *, clock: Any = time.time, max_entries: int | None = None
    ) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._clock = clock
        self._max_entries = max_entries
        try:
            self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            if str(self._path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA busy_timeout = 10000")
            self._migrate()
        except sqlite3.Error as error:  # pragma: no cover - 磁盘/权限故障
            raise MemoryStoreError(f"打开记忆库失败：{self._path}") from error

    def _now(self) -> float:
        return float(self._clock())

    def _enforce_capacity(self) -> None:
        """知识点：LRU 容量上限（单条 DELETE + 子查询，不把全表读进内存）。

        ``last_accessed_at`` 为 NULL 时退化到写入时间，保证「从没被读过」的旧记录先被淘汰。
        """
        if self._max_entries is None:
            return
        total = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        overflow = int(total) - self._max_entries
        if overflow > 0:
            self._conn.execute(
                "DELETE FROM memories WHERE id IN ("
                "SELECT id FROM memories "
                "ORDER BY COALESCE(last_accessed_at, updated_at) ASC LIMIT ?)",
                (overflow,),
            )

    @property
    def path(self) -> Path:
        return self._path

    def _migrate(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    scope TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    importance REAL NOT NULL,
                    key TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    expires_at REAL,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    last_accessed_at REAL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_owner ON memories(scope, owner_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_expires ON memories(expires_at)"
            )
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_key "
                "ON memories(scope, owner_id, key) WHERE key IS NOT NULL"
            )
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version < self.SCHEMA_VERSION:
                self._conn.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")

    def upsert(self, record: MemoryRecord) -> MemoryRecord:
        stored = record
        with self._lock, self._conn:
            if record.key:
                row = self._conn.execute(
                    "SELECT * FROM memories WHERE scope=? AND owner_id=? AND key=?",
                    (record.scope, record.owner_id, record.key),
                ).fetchone()
                if row is not None:
                    previous = self._to_record(row)
                    stored = replace(
                        previous,
                        content=record.content,
                        tags=record.tags,
                        importance=record.importance,
                        updated_at=record.updated_at,
                        expires_at=record.expires_at,
                        metadata=record.metadata,
                    )
                    self._write(stored, insert=False)
                    return stored
            self._write(stored, insert=True)
            self._enforce_capacity()
        return stored

    def _write(self, record: MemoryRecord, *, insert: bool) -> None:
        payload = (
            record.scope,
            record.owner_id,
            record.content,
            json.dumps(list(record.tags), ensure_ascii=False),
            float(record.importance),
            record.key,
            float(record.created_at),
            float(record.updated_at),
            None if record.expires_at is None else float(record.expires_at),
            int(record.access_count),
            None if record.last_accessed_at is None else float(record.last_accessed_at),
            json.dumps(dict(record.metadata), ensure_ascii=False),
        )
        if insert:
            self._conn.execute(
                "INSERT OR REPLACE INTO memories (scope, owner_id, content, tags_json, importance,"
                " key, created_at, updated_at, expires_at, access_count, last_accessed_at,"
                " metadata_json, id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (*payload, record.id),
            )
        else:
            self._conn.execute(
                "UPDATE memories SET scope=?, owner_id=?, content=?, tags_json=?, importance=?,"
                " key=?, created_at=?, updated_at=?, expires_at=?, access_count=?,"
                " last_accessed_at=?, metadata_json=? WHERE id=?",
                (*payload, record.id),
            )

    @staticmethod
    def _to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            scope=row["scope"],
            owner_id=row["owner_id"],
            content=row["content"],
            tags=tuple(json.loads(row["tags_json"])),
            importance=float(row["importance"]),
            key=row["key"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            expires_at=None if row["expires_at"] is None else float(row["expires_at"]),
            access_count=int(row["access_count"]),
            last_accessed_at=(
                None if row["last_accessed_at"] is None else float(row["last_accessed_at"])
            ),
            metadata=json.loads(row["metadata_json"]),
        )

    def get(self, memory_id: str) -> MemoryRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return None if row is None else self._to_record(row)

    def delete(self, memory_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            return cursor.rowcount > 0

    def list(
        self,
        *,
        scope: str | None = None,
        owner_id: str | None = None,
        include_expired: bool = False,
        now: float | None = None,
        limit: int | None = None,
    ) -> list[MemoryRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if owner_id is not None:
            clauses.append("owner_id = ?")
            params.append(owner_id)
        if not include_expired:
            clauses.append("(expires_at IS NULL OR expires_at > ?)")
            params.append(self._now() if now is None else now)
        sql = "SELECT * FROM memories"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY updated_at DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._to_record(row) for row in rows]

    def purge_expired(self, now: float | None = None) -> int:
        current = self._now() if now is None else now
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (current,),
            )
            return max(0, cursor.rowcount)

    def touch(self, memory_id: str, now: float) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE memories SET access_count = access_count + 1, last_accessed_at = ?"
                " WHERE id = ?",
                (now, memory_id),
            )

    def stats(self, now: float | None = None) -> dict[str, Any]:
        current = self._now() if now is None else now
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            expired = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (current,),
            ).fetchone()[0]
        return {"backend": "sqlite", "entries": int(total), "expired": int(expired)}

    def clear(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM memories")

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.ProgrammingError:  # pragma: no cover - 重复关闭
                pass


# ---------------------------------------------------------------- 门面


class LongTermMemory:
    """长期记忆门面：写入 / 检索 / 更新 / 过期清理，按会话与任务隔离。

    典型用法::

        memory = LongTermMemory.from_config()
        memory.remember("退款需在签收后 7 天内申请", session_id=sid, tags=("policy",))
        hits = memory.recall("多久能退款", session_id=sid)
        memory.update(hits[0].record.id, importance=0.9)
        memory.purge_expired()

    Args:
        store: 存储后端；缺省按配置构造（``MEMORY_BACKEND``）
        ttl_seconds: 默认存活秒数（``None`` 表示不过期）
        max_entries: 内存后端容量上限
        recall_top_k: 默认返回条数
        min_score: 默认最低分（低于它视为不相关，宁缺毋滥）
        context_max_chars: 注入提示词时的最大字符数
        clock: 时间注入点（测试里可拨表，避免 sleep）
        half_life_seconds: 时间衰减半衰期
    """

    def __init__(
        self,
        store: MemoryStore | None = None,
        *,
        ttl_seconds: int | None = None,
        max_entries: int | None = None,
        recall_top_k: int | None = None,
        min_score: float | None = None,
        context_max_chars: int | None = None,
        clock: Any = time.time,
        half_life_seconds: float = DEFAULT_HALF_LIFE_SECONDS,
    ) -> None:
        cfg = config_module.config
        # 先固定时钟，再建后端：让「门面判断过期」与「存储过滤过期」用同一个时点，
        # 否则拨表/跨时区场景会出现「门面认为有效、存储认为过期」的诡异结果。
        self._clock = clock
        self._store: MemoryStore = (
            store if store is not None else self._build_store(max_entries, self._clock)
        )
        self.ttl_seconds = cfg.memory_ttl_seconds if ttl_seconds is None else ttl_seconds
        self.recall_top_k = cfg.memory_recall_top_k if recall_top_k is None else recall_top_k
        self.min_score = cfg.memory_min_score if min_score is None else min_score
        self.context_max_chars = (
            cfg.memory_context_max_chars if context_max_chars is None else context_max_chars
        )
        self._half_life = max(1.0, float(half_life_seconds))

    @staticmethod
    def _build_store(max_entries: int | None, clock: Any) -> MemoryStore:
        """按配置选择后端；SQLite 路径为空时落到默认库文件。"""
        backend = config_module.runtime_env("MEMORY_BACKEND", config_module.config.memory_backend)
        if backend == "sqlite":
            configured = config_module.runtime_env(
                "MEMORY_SQLITE_PATH", config_module.config.memory_sqlite_path
            )
            return SqliteMemoryStore(
                Path(configured) if configured else DEFAULT_SQLITE_PATH, clock=clock
            )
        if backend != "memory":
            raise MemoryStoreError(f"未知的记忆后端：{backend!r}")
        # memory 后端 = 进程内 SQLite（同一份实现、两种生命周期），
        # 不再维护「内存版/磁盘版」两套 CRUD，容量上限由 _enforce_capacity 统一保证。
        limit = config_module.config.memory_max_entries if max_entries is None else max_entries
        return SqliteMemoryStore(":memory:", clock=clock, max_entries=limit)

    @classmethod
    def from_config(cls, **kwargs: Any) -> LongTermMemory:
        """按环境配置构造（后端、TTL、容量、召回参数全部来自 ``config``）。"""
        return cls(**kwargs)

    # ------------------------------------------------------------ 写入

    def remember(
        self,
        content: str,
        *,
        session_id: str | None = None,
        task_id: str | None = None,
        user_id: str | None = None,
        scope: MemoryScope | str | None = None,
        tags: Iterable[str] = (),
        importance: float = 0.5,
        ttl_seconds: int | None = None,
        key: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryRecord:
        """写入一条记忆；``(scope, owner, key)`` 相同则覆盖旧内容。

        Raises:
            MemoryStoreError: 作用域缺必要标识（例如 ``scope='session'`` 但没给 session_id）
        """
        text = _WS.sub(" ", (content or "").strip())
        if not text:
            raise MemoryStoreError("记忆内容不能为空")
        resolved_scope, owner_id = self._resolve_owner(
            scope=scope, session_id=session_id, task_id=task_id, user_id=user_id
        )
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        now = float(self._clock())
        record = MemoryRecord(
            id=uuid.uuid4().hex,
            scope=resolved_scope,
            owner_id=owner_id,
            content=text,
            tags=tuple(dict.fromkeys(str(tag) for tag in tags if str(tag).strip())),
            importance=min(1.0, max(0.0, float(importance))),
            key=key,
            created_at=now,
            updated_at=now,
            expires_at=None if ttl is None or ttl <= 0 else now + ttl,
            metadata=dict(metadata or {}),
        )
        stored = self._store.upsert(record)
        log_event(
            "memory_written",
            session_id or owner_id,
            scope=stored.scope,
            memory_id=stored.id,
            overwritten=stored.id != record.id,
        )
        return stored

    # ------------------------------------------------------------ 检索

    def recall(
        self,
        query: str,
        *,
        session_id: str | None = None,
        task_id: str | None = None,
        user_id: str | None = None,
        scopes: Sequence[str] | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        tags: Iterable[str] | None = None,
        touch: bool = True,
    ) -> list[MemoryHit]:
        """按查询文本检索记忆，返回按融合分降序的命中列表。

        知识点：先把**候选集**收窄到允许的作用域（会话 / 任务 / 用户各自独立），
        再做词法打分——隔离在数据选择阶段完成，而不是靠分数过滤，
        这样即使两条记忆内容完全相同，也不会跨会话泄漏。
        """
        wanted_scopes = tuple(scopes or self._default_scopes(task_id))
        unknown = [scope for scope in wanted_scopes if scope not in SCOPES]
        if unknown:
            raise MemoryStoreError(f"未知的作用域：{unknown}")
        now = float(self._clock())
        candidates: list[MemoryRecord] = []
        for scope in wanted_scopes:
            owner_id = self._owner_for(scope, session_id, task_id, user_id)
            if owner_id is None:
                continue
            candidates.extend(
                self._store.list(scope=scope, owner_id=owner_id, include_expired=False, now=now)
            )
        wanted_tags = {str(tag) for tag in (tags or ())}
        if wanted_tags:
            candidates = [record for record in candidates if wanted_tags & set(record.tags)]
        if not candidates:
            return []

        hits = self._rank(query, candidates, now)
        limit = self.recall_top_k if top_k is None else int(top_k)
        threshold = self.min_score if min_score is None else float(min_score)
        selected = [hit for hit in hits if hit.score >= threshold][: max(0, limit)]
        if touch:
            for hit in selected:
                self._store.touch(hit.record.id, now)
        log_event(
            "memory_recalled",
            session_id or task_id or user_id or "-",
            candidates=len(candidates),
            matched=len(selected),
        )
        return selected

    def _rank(self, query: str, records: list[MemoryRecord], now: float) -> list[MemoryHit]:
        """计算融合分：相关度 + 覆盖率 + 重要度 + 时间衰减。

        知识点：``idf`` 用 ``log(1 + (N - df + 0.5) / (df + 0.5))``，命中越稀有的词权重越高；
        词频用 ``tf / (tf + k1)`` 做饱和，避免长文本靠重复词刷分。
        """
        query_terms = tokenize(query)
        unique_terms = list(dict.fromkeys(query_terms))
        if not unique_terms or not records:
            return []

        doc_terms = {
            record.id: Counter(tokenize(record.content + " " + " ".join(record.tags)))
            for record in records
        }
        total = len(records)
        df: Counter = Counter()
        for counts in doc_terms.values():
            df.update(counts.keys())

        max_idf = math.log(1 + (total + 0.5) / 0.5)
        hits: list[MemoryHit] = []
        for record in records:
            counts = doc_terms[record.id]
            relevance = 0.0
            matched: list[str] = []
            for term in unique_terms:
                freq = counts.get(term, 0)
                if not freq:
                    continue
                matched.append(term)
                idf = math.log(1 + (total - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
                relevance += idf * (freq / (freq + _TF_SATURATION))
            if not matched:
                continue
            # 归一化到 0~1：分母取「每个查询词都以最大 idf 命中」的理论上界。
            normalizer = max(1e-9, max_idf * len(unique_terms) * (1.0 / (1.0 + _TF_SATURATION)))
            relevance = min(1.0, relevance / normalizer)
            coverage = len(matched) / len(unique_terms)
            recency = self._recency(record, now)
            score = (
                WEIGHT_RELEVANCE * relevance
                + WEIGHT_COVERAGE * coverage
                + WEIGHT_IMPORTANCE * record.importance
                + WEIGHT_RECENCY * recency
            )
            hits.append(
                MemoryHit(record=record, score=round(score, 6), matched_terms=tuple(matched))
            )
        hits.sort(key=lambda hit: (-hit.score, -hit.record.updated_at, hit.record.id))
        return hits

    def _recency(self, record: MemoryRecord, now: float) -> float:
        """半衰期衰减：``0.5 ** (age / half_life)``，新记忆接近 1，旧记忆趋近 0。"""
        age = max(0.0, now - (record.updated_at or record.created_at))
        return 0.5 ** (age / self._half_life)

    # ------------------------------------------------------------ 更新 / 删除 / 清理

    def get(self, memory_id: str) -> MemoryRecord | None:
        """按 id 取一条（不做作用域校验；调用方应自证有权访问）。"""
        return self._store.get(memory_id)

    def update(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        tags: Iterable[str] | None = None,
        importance: float | None = None,
        ttl_seconds: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryRecord:
        """更新指定记忆；不存在或已过期抛 :class:`MemoryNotFound`。

        ``ttl_seconds`` 语义是「从现在起重新计时」：``0`` 或负数表示改为永不过期。
        """
        record = self._store.get(memory_id)
        if record is None:
            raise MemoryNotFound(f"记忆不存在：{memory_id}")
        now = float(self._clock())
        if record.is_expired(now):
            self._store.delete(memory_id)
            raise MemoryNotFound(f"记忆已过期：{memory_id}")
        updated = replace(
            record,
            content=_WS.sub(" ", content.strip()) if content is not None else record.content,
            tags=record.tags if tags is None else tuple(dict.fromkeys(str(tag) for tag in tags)),
            importance=(
                record.importance if importance is None else min(1.0, max(0.0, float(importance)))
            ),
            updated_at=now,
            expires_at=(
                record.expires_at
                if ttl_seconds is None
                else (None if ttl_seconds <= 0 else now + ttl_seconds)
            ),
            metadata=record.metadata if metadata is None else dict(metadata),
        )
        stored = self._store.upsert(updated)
        log_event("memory_updated", record.owner_id, memory_id=memory_id, scope=record.scope)
        return stored

    def forget(self, memory_id: str) -> bool:
        """删除一条记忆；返回是否真的删掉了。"""
        return self._store.delete(memory_id)

    def forget_scope(
        self,
        *,
        session_id: str | None = None,
        task_id: str | None = None,
        user_id: str | None = None,
        scope: MemoryScope | str | None = None,
    ) -> int:
        """清空某个维度下的全部记忆（会话结束 / 任务取消时用）。"""
        resolved_scope, owner_id = self._resolve_owner(
            scope=scope, session_id=session_id, task_id=task_id, user_id=user_id
        )
        records = self._store.list(scope=resolved_scope, owner_id=owner_id, include_expired=True)
        removed = sum(1 for record in records if self._store.delete(record.id))
        log_event("memory_scope_cleared", owner_id, scope=resolved_scope, removed=removed)
        return removed

    def purge_expired(self) -> int:
        """物理清理过期记忆；返回清理条数（可放进定时任务或请求收尾）。"""
        removed = self._store.purge_expired(float(self._clock()))
        if removed:
            log_event("memory_purged", "-", removed=removed)
        return removed

    def stats(self) -> dict[str, Any]:
        """后端统计（条数 / 过期数 / 容量），供 ``/metrics`` 与 doctor 使用。"""
        return self._store.stats(float(self._clock()))

    def close(self) -> None:
        """释放后端资源（SQLite 连接），lifespan 关闭时调用。"""
        self._store.close()

    # ------------------------------------------------------------ 与 Agent 集成

    def enrich_task(
        self,
        task: str,
        *,
        session_id: str | None = None,
        task_id: str | None = None,
        user_id: str | None = None,
        top_k: int | None = None,
    ) -> str:
        """把召回的记忆拼到任务前面，作为「已知背景」注入。

        知识点：**注入要可审计、可关闭、有上限**。这里显式标注「仅供参考、以当前证据为准」，
        并对字符数截断——记忆是模型生成的二手结论，不能让它变成不可质疑的指令源
        （提示注入防御的一部分）。
        """
        hits = self.recall(
            task, session_id=session_id, task_id=task_id, user_id=user_id, top_k=top_k
        )
        if not hits:
            return task
        lines: list[str] = []
        used = 0
        for index, hit in enumerate(hits, start=1):
            line = f"{index}. {hit.content}"
            if used + len(line) > self.context_max_chars:
                break
            lines.append(line)
            used += len(line)
        if not lines:
            return task
        block = (
            "\n\n[长期记忆]以下为此前记录的相关背景，仅供参考；"
            "如与当前证据冲突，以当前问题与检索结果为准：\n" + "\n".join(lines)
        )
        return f"{task}{block}"

    def record_run(
        self,
        task: str,
        answer: str,
        *,
        session_id: str,
        task_id: str | None = None,
        user_id: str | None = None,
        importance: float = 0.4,
        ttl_seconds: int | None = None,
        tags: Iterable[str] = ("run",),
    ) -> MemoryRecord:
        """把一次任务的结果写成记忆。

        默认用任务文本的稳定哈希做 ``key``：同一任务重复跑只覆盖不增殖
        （知识点：幂等键 = 可重复执行的写入）。
        """
        content = f"任务：{task.strip()[:300]}\n结论：{(answer or '').strip()[:500]}"
        return self.remember(
            content,
            session_id=session_id,
            task_id=task_id,
            user_id=user_id,
            tags=tags,
            importance=importance,
            ttl_seconds=ttl_seconds,
            key=f"run:{_stable_hash(task.strip())}",
            metadata={"source": "run", "session_id": session_id},
        )

    # ------------------------------------------------------------ 内部

    @staticmethod
    def _default_scopes(task_id: str | None) -> tuple[str, ...]:
        """缺省检索范围：给了任务就是「任务 + 用户」，否则「会话 + 用户」。"""
        return ("task", "user") if task_id else ("session", "user")

    @staticmethod
    def _owner_for(
        scope: str,
        session_id: str | None,
        task_id: str | None,
        user_id: str | None,
    ) -> str | None:
        if scope == "session":
            return session_id
        if scope == "task":
            return task_id
        if scope == "user":
            return user_id or "default"
        return None

    def _resolve_owner(
        self,
        *,
        scope: MemoryScope | str | None,
        session_id: str | None,
        task_id: str | None,
        user_id: str | None,
    ) -> tuple[str, str]:
        """推断（scope, owner）：显式 scope 优先，否则按给定标识降级。"""
        if scope is None:
            if task_id:
                scope = "task"
            elif session_id:
                scope = "session"
            else:
                scope = "user"
        if scope not in SCOPES:
            raise MemoryStoreError(f"未知的作用域：{scope!r}")
        owner_id = self._owner_for(scope, session_id, task_id, user_id)
        if owner_id is None:
            required = {"session": "session_id", "task": "task_id", "user": "user_id"}[scope]
            raise MemoryStoreError(f"scope={scope} 时必须提供 {required}")
        return str(scope), str(owner_id)


# `Counter` 用于 _rank 的词频统计（已在文件头部与 OrderedDict 一起导入）。

__all__ = [
    "DEFAULT_HALF_LIFE_SECONDS",
    "DEFAULT_SQLITE_PATH",
    "SCOPES",
    "LongTermMemory",
    "MemoryHit",
    "MemoryRecord",
    "MemoryScope",
    "MemoryStore",
    "SqliteMemoryStore",
    "tokenize",
]
