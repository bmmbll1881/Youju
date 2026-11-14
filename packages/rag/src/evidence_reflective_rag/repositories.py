"""Repository 层：把 SQL 结果映射为领域 DTO，封装全部数据访问。

工程化要点（面试知识点）
------------------------
- **消除 N+1**：``list_knowledge_bases`` / ``list_index_versions`` 用单条
  ``SELECT *`` 批量映射替代「先取 id 再逐个 get」；``replace_index_chunks`` 用
  批量 ``IN`` 查询一次性校验文档归属；``delete_knowledge_base`` 用一条
  ``NOT EXISTS`` 子查询算孤儿对象。
- **单事务读-改-写**：``delete_knowledge_base`` 把存在性检查、统计、孤儿计算、
  DELETE 全部放进一个 ``transaction()``（``BEGIN IMMEDIATE``），避免跨连接竞态。
- **WAL + 写者串行化**：写路径走独立事务连接，读路径走线程本地长连接（见 db.py）。
"""

import json
from datetime import datetime

from .ids import new_id, utc_now
from .schemas import (
    Chunk,
    Document,
    DocumentStatus,
    FailureReport,
    FailureType,
    IndexStatus,
    IndexVersion,
    KnowledgeBase,
    Route,
    Run,
    SourceLocation,
    TraceEvent,
)


class Repository:
    def __init__(self, db):
        self.db = db

    # Knowledge Base

    def create_knowledge_base(self, name):
        obj = KnowledgeBase(
            id=new_id("kb_"),
            name=name,
            created_at=utc_now(),
        )
        self.db.execute(
            "INSERT INTO knowledge_bases VALUES (?,?,?,?)",
            (obj.id, obj.name, obj.created_at.isoformat(), None),
        )
        return obj

    @staticmethod
    def _kb(r):
        return KnowledgeBase(
            id=r["id"],
            name=r["name"],
            created_at=datetime.fromisoformat(r["created_at"]),
            active_index_version_id=r["active_index_version_id"],
        )

    def get_knowledge_base(self, kb_id):
        r = self.db.fetch_one("SELECT * FROM knowledge_bases WHERE id=?", (kb_id,))
        return self._kb(r) if r else None

    def find_knowledge_base_by_name(self, name):
        """Return the newest knowledge base with an exact name, if present."""
        r = self.db.fetch_one(
            "SELECT id FROM knowledge_bases WHERE name=? ORDER BY created_at DESC LIMIT 1",
            (name,),
        )
        return self.get_knowledge_base(r["id"]) if r else None

    def list_knowledge_bases(self):
        """Return every knowledge base in creation order.

        知识点：N+1 -> 单条 SQL。旧实现逐个 ``get_knowledge_base`` 再查一次，
        现在一次 ``SELECT *`` 直接映射，连接/查询次数从 O(N) 降为 O(1)。
        """
        return [
            self._kb(r)
            for r in self.db.fetch_all("SELECT * FROM knowledge_bases ORDER BY created_at, id")
        ]

    # Document

    def create_document(self, knowledge_base_id, filename, content_sha256, object_path):
        o = Document(
            id=new_id("doc_"),
            knowledge_base_id=knowledge_base_id,
            filename=filename,
            content_sha256=content_sha256,
            object_path=object_path,
            created_at=utc_now(),
        )
        self.db.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
            (
                o.id,
                o.knowledge_base_id,
                o.filename,
                o.content_sha256,
                o.object_path,
                o.status.value,
                o.created_at.isoformat(),
            ),
        )
        return o

    @staticmethod
    def _doc(r):
        return Document(
            id=r["id"],
            knowledge_base_id=r["knowledge_base_id"],
            filename=r["filename"],
            content_sha256=r["content_sha256"],
            object_path=r["object_path"],
            status=DocumentStatus(r["status"]),
            created_at=datetime.fromisoformat(r["created_at"]),
        )

    def get_document(self, i):
        r = self.db.fetch_one("SELECT * FROM documents WHERE id=?", (i,))
        return self._doc(r) if r else None

    def list_documents(self, k):
        return [
            self._doc(r)
            for r in self.db.fetch_all(
                "SELECT * FROM documents WHERE knowledge_base_id=? ORDER BY created_at",
                (k,),
            )
        ]

    def get_ready_documents(self, k):
        return [d for d in self.list_documents(k) if d.status is DocumentStatus.READY]

    def update_document_status(self, i, status):
        self.db.execute(
            "UPDATE documents SET status=? WHERE id=?",
            ((status.value if hasattr(status, "value") else status), i),
        )
        return self.get_document(i)

    # 知识库生命周期
    def knowledge_base_stats(self, kb_id: str) -> dict[str, int]:
        """统计一个知识库的文档/索引/问答记录数量（供管理命令展示）。"""
        document_count = self.db.fetch_one(
            "SELECT COUNT(*) AS n FROM documents WHERE knowledge_base_id=?", (kb_id,)
        )["n"]
        index_count = self.db.fetch_one(
            "SELECT COUNT(*) AS n FROM index_versions WHERE knowledge_base_id=?", (kb_id,)
        )["n"]
        run_count = self.db.fetch_one(
            "SELECT COUNT(*) AS n FROM runs WHERE knowledge_base_id=?", (kb_id,)
        )["n"]
        chunk_count = self.db.fetch_one(
            "SELECT COUNT(*) AS n FROM chunks WHERE index_version_id IN "
            "(SELECT id FROM index_versions WHERE knowledge_base_id=?)",
            (kb_id,),
        )["n"]
        # 活跃索引的片段数才是「当前实际检索规模」，历史版本只是没被清理
        active_id = self.resolve_active_index(kb_id)
        active_chunks = (
            self.db.fetch_one(
                "SELECT COUNT(*) AS n FROM chunks WHERE index_version_id=?", (active_id,)
            )["n"]
            if active_id
            else 0
        )
        return {
            "documents": document_count,
            "index_versions": index_count,
            "chunks": chunk_count,
            "active_chunks": active_chunks,
            "runs": run_count,
        }

    def delete_knowledge_base(self, kb_id: str) -> dict[str, object] | None:
        """删除知识库及其文档、索引、问答与失败记录（外键级联）。

        对象文件**不在这里删**：``objects/<sha256>`` 是内容寻址的，可能被其它知识库的文档
        共享。这里只返回「删除后不再被引用的 sha256」，由调用方决定是否回收磁盘。

        工程化要点（知识点）：
        - **单事务**：查存在性 -> 统计 -> 查孤儿 -> DELETE 全在 ``transaction()`` 的
          ``BEGIN IMMEDIATE`` 里完成，避免跨多次独立连接的读-改-写竞态（中途被并发写入
          会算出错误统计或误删/漏删）。
        - **N+1 -> 批量**：统计用一条多子查询 SQL；孤儿判定用单条 ``NOT EXISTS``
          + ``DISTINCT``，不再逐文档 COUNT。

        Returns:
            删除统计；知识库不存在时返回 ``None``。
        """
        # 所有查询都走同一个事务连接，绝不混用 self.db.fetch_* 的线程本地连接。
        with self.db.transaction() as connection:
            kb_row = connection.execute(
                "SELECT name, active_index_version_id FROM knowledge_bases WHERE id=?", (kb_id,)
            ).fetchone()
            if kb_row is None:
                return None
            name = kb_row["name"]
            active_id = kb_row["active_index_version_id"]

            stats = connection.execute(
                """
                SELECT
                  (SELECT COUNT(*) FROM documents WHERE knowledge_base_id=?) AS documents,
                  (SELECT COUNT(*) FROM index_versions WHERE knowledge_base_id=?) AS index_versions,
                  (SELECT COUNT(*) FROM runs WHERE knowledge_base_id=?) AS runs,
                  (SELECT COUNT(*) FROM chunks WHERE index_version_id IN
                     (SELECT id FROM index_versions WHERE knowledge_base_id=?)) AS chunks
                """,
                (kb_id, kb_id, kb_id, kb_id),
            ).fetchone()
            active_chunks = (
                connection.execute(
                    "SELECT COUNT(*) AS n FROM chunks WHERE index_version_id=?", (active_id,)
                ).fetchone()["n"]
                if active_id
                else 0
            )

            # 孤儿对象：本库文档的 sha256，且不存在任何其它知识库的同 sha 文档引用。
            orphan_rows = connection.execute(
                """
                SELECT DISTINCT d.content_sha256 FROM documents d
                WHERE d.knowledge_base_id=?
                  AND NOT EXISTS (
                    SELECT 1 FROM documents other
                    WHERE other.content_sha256=d.content_sha256
                      AND other.knowledge_base_id!=?
                  )
                """,
                (kb_id, kb_id),
            ).fetchall()
            orphan_shas = [row["content_sha256"] for row in orphan_rows]

            connection.execute("DELETE FROM knowledge_bases WHERE id=?", (kb_id,))
            connection.commit()

        return {
            "id": kb_id,
            "name": name,
            "documents": stats["documents"],
            "index_versions": stats["index_versions"],
            "chunks": stats["chunks"],
            "active_chunks": active_chunks,
            "runs": stats["runs"],
            "object_shas": orphan_shas,
        }

    # Run

    def create_run(self, k, q):
        o = Run(
            id=new_id("run_"),
            knowledge_base_id=k,
            question=q,
            created_at=utc_now(),
        )
        self.db.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
            (o.id, k, q, o.status, None, None, o.created_at.isoformat(), None),
        )
        return o

    def get_run(self, i):
        r = self.db.fetch_one("SELECT * FROM runs WHERE id=?", (i,))
        if not r:
            return None
        return Run(
            id=r["id"],
            knowledge_base_id=r["knowledge_base_id"],
            question=r["question"],
            status=r["status"],
            route=Route(r["route"]) if r["route"] else None,
            answer=r["answer"],
            created_at=datetime.fromisoformat(r["created_at"]),
            completed_at=(datetime.fromisoformat(r["completed_at"]) if r["completed_at"] else None),
        )

    def complete_run(self, i, route, answer=None):
        self.db.execute(
            "UPDATE runs SET status=?,route=?,answer=?,completed_at=? WHERE id=?",
            (
                "completed",
                route.value if hasattr(route, "value") else route,
                answer,
                utc_now().isoformat(),
                i,
            ),
        )

    # Trace

    def append_trace(self, i: str, stage: str, payload: dict | None = None) -> int:
        row = self.db.fetch_one(
            """
            INSERT INTO trace_events (run_id, sequence, stage, payload_json, created_at)
            VALUES (?, (SELECT COALESCE(MAX(sequence),0)+1 FROM trace_events WHERE run_id=?), ?, ?, ?)
            RETURNING sequence
            """,
            (i, i, stage, json.dumps(payload or {}, ensure_ascii=False), utc_now().isoformat()),
        )
        return row["sequence"]

    def list_traces(self, i):
        return [
            TraceEvent(
                run_id=r["run_id"],
                sequence=r["sequence"],
                stage=r["stage"],
                payload=json.loads(r["payload_json"]),
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in self.db.fetch_all(
                "SELECT * FROM trace_events WHERE run_id=? ORDER BY sequence",
                (i,),
            )
        ]

    # Index Version

    def create_index_version(self, k, config, manifest, chunk_count):
        i = new_id("idx_")
        now = utc_now()
        self.db.execute(
            "INSERT INTO index_versions VALUES (?,?,?,?,?,?,?,?)",
            (
                i,
                k,
                "building",
                json.dumps(config),
                json.dumps(manifest),
                chunk_count,
                now.isoformat(),
                None,
            ),
        )
        return i

    @staticmethod
    def _index_version(r):
        return IndexVersion(
            id=r["id"],
            knowledge_base_id=r["knowledge_base_id"],
            status=IndexStatus(r["status"]),
            config=json.loads(r["config_json"]),
            document_manifest=json.loads(r["document_manifest_json"]),
            chunk_count=r["chunk_count"],
            created_at=datetime.fromisoformat(r["created_at"]),
            activated_at=(datetime.fromisoformat(r["activated_at"]) if r["activated_at"] else None),
        )

    def get_index_version(self, index_id):
        r = self.db.fetch_one("SELECT * FROM index_versions WHERE id=?", (index_id,))
        return self._index_version(r) if r else None

    def list_index_versions(self, kb_id):
        """单条 SQL 返回全部版本（消除逐个 get_index_version 的 N+1）。"""
        return [
            self._index_version(r)
            for r in self.db.fetch_all(
                "SELECT * FROM index_versions WHERE knowledge_base_id=? ORDER BY created_at",
                (kb_id,),
            )
        ]

    def update_index_status(self, i, status):
        self.db.execute(
            "UPDATE index_versions SET status=? WHERE id=?",
            (status.value if hasattr(status, "value") else status, i),
        )

    def replace_index_chunks(self, index_id, chunks):
        with self.db.transaction() as connection:
            version = connection.execute(
                "SELECT knowledge_base_id, status, config_json FROM index_versions WHERE id=?",
                (index_id,),
            ).fetchone()
            if version is None:
                raise ValueError("index version not found")
            if version["status"] != IndexStatus.BUILDING.value:
                raise ValueError("only building index versions can replace chunks")

            config = json.loads(version["config_json"])
            expected_dim = config.get("embedding_dimensions")
            if not isinstance(expected_dim, int) or expected_dim < 1:
                raise ValueError("index version has invalid embedding dimensions")

            # 知识点：N+1 -> 批量 IN。旧实现逐 chunk 查一次 documents，
            # 现在一条 ``SELECT id ... WHERE id IN (...)`` 取回全部合法文档 id。
            document_ids = {chunk["document_id"] for chunk in chunks}
            valid_documents: set[str] = set()
            if document_ids:
                placeholders = ",".join("?" * len(document_ids))
                valid_documents = {
                    row["id"]
                    for row in connection.execute(
                        f"SELECT id FROM documents WHERE id IN ({placeholders}) "
                        "AND knowledge_base_id=?",
                        (*document_ids, version["knowledge_base_id"]),
                    ).fetchall()
                }

            rows = []
            for chunk in chunks:
                embedding = chunk["embedding"]
                if len(embedding) != expected_dim:
                    raise ValueError("chunk embedding dimension does not match index version")
                if chunk["source"].get("document_id") != chunk["document_id"]:
                    raise ValueError("chunk source document does not match chunk document")
                if chunk["document_id"] not in valid_documents:
                    raise ValueError("chunk document does not belong to index knowledge base")
                rows.append(
                    {
                        "id": new_id("chk_"),
                        "document_id": chunk["document_id"],
                        "ordinal": chunk["ordinal"],
                        "text": chunk["text"],
                        "contextual_text": chunk["contextual_text"],
                        "source": json.dumps(chunk["source"]),
                        "embedding": json.dumps(embedding),
                        "dim": len(embedding),
                        "level": chunk.get("level", "flat"),
                        "parent_ordinal": chunk.get("parent_ordinal"),
                    }
                )

            connection.execute("DELETE FROM chunks WHERE index_version_id=?", (index_id,))

            # 知识点：父子链接要在同一事务里解析。父块先插入并记下 ordinal→id，
            # 子块再按 parent_ordinal 回填 parent_id——否则子块会指向不存在的行
            # （外键在 SQLite 里默认不校验跨行的"顺序"，只能靠代码保证）。
            ordinal_to_id: dict[int, str] = {}
            schema_columns = (
                "id, index_version_id, document_id, ordinal, text, contextual_text,"
                " source_json, embedding, embedding_dim, level, parent_id"
            )

            def _insert(row: dict, parent_id: str | None) -> None:
                connection.execute(
                    f"INSERT INTO chunks ({schema_columns}) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        row["id"],
                        index_id,
                        row["document_id"],
                        row["ordinal"],
                        row["text"],
                        row["contextual_text"],
                        row["source"],
                        row["embedding"],
                        row["dim"],
                        row["level"],
                        parent_id,
                    ),
                )

            for row in rows:
                if row["level"] == "parent":
                    _insert(row, None)
                    ordinal_to_id[int(row["ordinal"])] = row["id"]
            for row in rows:
                if row["level"] == "parent":
                    continue
                parent_id = (
                    ordinal_to_id.get(int(row["parent_ordinal"]))
                    if row["parent_ordinal"] is not None
                    else None
                )
                _insert(row, parent_id)

            connection.execute(
                "UPDATE index_versions SET chunk_count=? WHERE id=?",
                (len(rows), index_id),
            )
            connection.commit()

    def activate_index_version(self, index_id, kb_id):
        with self.db.transaction() as c:
            version = c.execute(
                "SELECT knowledge_base_id, status, chunk_count FROM index_versions WHERE id=?",
                (index_id,),
            ).fetchone()

            if version is None:
                raise ValueError("index version not found")
            if version["knowledge_base_id"] != kb_id:
                raise ValueError("index version does not belong to knowledge base")
            if version["status"] not in {
                IndexStatus.BUILDING.value,
                IndexStatus.INACTIVE.value,
            }:
                raise ValueError("only building or inactive index versions can be activated")
            if c.execute("SELECT 1 FROM knowledge_bases WHERE id=?", (kb_id,)).fetchone() is None:
                raise ValueError("knowledge base not found")
            actual_chunk_count = c.execute(
                "SELECT COUNT(*) FROM chunks WHERE index_version_id=?", (index_id,)
            ).fetchone()[0]
            if actual_chunk_count != version["chunk_count"]:
                raise ValueError("index version chunk count does not match stored chunks")

            now = utc_now().isoformat()
            c.execute(
                "UPDATE index_versions SET status='inactive' "
                "WHERE knowledge_base_id=? AND status='active' AND id<>?",
                (kb_id, index_id),
            )
            c.execute(
                "UPDATE index_versions SET status='active', activated_at=? WHERE id=?",
                (now, index_id),
            )
            c.execute(
                "UPDATE knowledge_bases SET active_index_version_id=? WHERE id=?",
                (index_id, kb_id),
            )
            c.commit()

    def resolve_active_index(self, k):
        r = self.db.fetch_one(
            "SELECT active_index_version_id FROM knowledge_bases WHERE id=?", (k,)
        )
        return r["active_index_version_id"] if r else None

    # Chunk

    @staticmethod
    def _chunk(r):
        keys = set(r.keys())
        return Chunk(
            id=r["id"],
            index_version_id=r["index_version_id"],
            document_id=r["document_id"],
            ordinal=r["ordinal"],
            text=r["text"],
            contextual_text=r["contextual_text"],
            source=SourceLocation.model_validate(json.loads(r["source_json"])),
            embedding=json.loads(r["embedding"]),
            # 旧库（v3 之前）没有这两列；迁移后列一定存在，这里仍做兼容读取。
            level=r["level"] if "level" in keys else "flat",
            parent_id=r["parent_id"] if "parent_id" in keys else None,
        )

    def load_dense_chunks(self, index_id, level=None):
        """按版本取块；``level`` 用于只取某一级（父子分块时检索只取 child）。"""
        if level is None:
            rows = self.db.fetch_all(
                "SELECT * FROM chunks WHERE index_version_id=? ORDER BY ordinal",
                (index_id,),
            )
        else:
            rows = self.db.fetch_all(
                "SELECT * FROM chunks WHERE index_version_id=? AND level=? ORDER BY ordinal",
                (index_id, level),
            )
        return [self._chunk(r) for r in rows]

    def load_chunks_by_ids(self, ids):
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        return [
            self._chunk(r)
            for r in self.db.fetch_all(f"SELECT * FROM chunks WHERE id IN ({placeholders})", ids)
        ]

    def load_children(self, index_id):
        """取某版本的全部子块（父子分块下用于「父块召回 → 子块上下文」回填）。"""
        return [
            self._chunk(r)
            for r in self.db.fetch_all(
                "SELECT * FROM chunks WHERE index_version_id=? AND level='child' ORDER BY ordinal",
                (index_id,),
            )
        ]

    # Failure Attribution

    def save_failure_and_complete_run(
        self,
        run_id: str,
        report: FailureReport,
        route: Route,
    ) -> None:
        """保存失败报告并完成运行"""
        now = utc_now().isoformat()
        _FAILURE_REPORT_UPSERT = """
            INSERT INTO failure_reports (
                id, run_id, failure_type, root_cause, detail,
                evidence_chunk_ids_json, verifier_issue_ids_json,
                suggested_strategy, confidence, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                failure_type             = excluded.failure_type,
                root_cause               = excluded.root_cause,
                detail                   = excluded.detail,
                evidence_chunk_ids_json  = excluded.evidence_chunk_ids_json,
                verifier_issue_ids_json  = excluded.verifier_issue_ids_json,
                suggested_strategy       = excluded.suggested_strategy,
                confidence               = excluded.confidence
        """
        with self.db.transaction() as connection:
            connection.execute(
                _FAILURE_REPORT_UPSERT,
                (
                    report.id,
                    run_id,
                    report.failure_type.value,
                    report.root_cause,
                    report.detail,
                    self.db.dumps(report.evidence_chunk_ids),
                    self.db.dumps(report.verifier_issue_ids),
                    report.suggested_strategy,
                    report.confidence,
                    report.created_at.isoformat(),
                ),
            )

            connection.execute(
                """
                INSERT INTO failure_report_history (
                    id, run_id, failure_type, root_cause, detail,
                    evidence_chunk_ids_json, verifier_issue_ids_json,
                    suggested_strategy, confidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.id,
                    run_id,
                    report.failure_type.value,
                    report.root_cause,
                    report.detail,
                    self.db.dumps(report.evidence_chunk_ids),
                    self.db.dumps(report.verifier_issue_ids),
                    report.suggested_strategy,
                    report.confidence,
                    report.created_at.isoformat(),
                ),
            )

            connection.execute(
                """
                INSERT INTO trace_events (run_id, sequence, stage, payload_json, created_at)
                VALUES (?, (SELECT COALESCE(MAX(sequence),0)+1 FROM trace_events WHERE run_id=?), ?, ?, ?)
                """,
                (
                    run_id,  # VALUES 中的 run_id
                    run_id,  # 子查询中的 run_id
                    "failure_attribution",  # stage
                    self.db.dumps(
                        {  # payload_json
                            "failure_report_id": report.id,
                            "failure_type": report.failure_type.value,
                            "root_cause": report.root_cause,
                            "detail": report.detail,
                            "suggested_strategy": report.suggested_strategy,
                            "confidence": report.confidence,
                            "evidence_chunk_ids": report.evidence_chunk_ids,
                            "verifier_issue_ids": report.verifier_issue_ids,
                        }
                    ),
                    now,
                ),
            )

            connection.execute(
                """
                UPDATE runs
                   SET status = ?, route = ?, completed_at = ?
                 WHERE id = ?
                """,
                ("completed", route.value, now, run_id),
            )

    def list_failure_reports(self, run_id: str) -> list[FailureReport]:
        """返回运行期间按时间顺序记录的全部失败报告。"""
        return [
            FailureReport(
                id=row["id"],
                run_id=row["run_id"],
                failure_type=FailureType(row["failure_type"]),
                root_cause=row["root_cause"],
                detail=row["detail"],
                evidence_chunk_ids=self.db.loads(row["evidence_chunk_ids_json"]) or [],
                verifier_issue_ids=self.db.loads(row["verifier_issue_ids_json"]) or [],
                suggested_strategy=row["suggested_strategy"],
                confidence=row["confidence"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in self.db.fetch_all(
                "SELECT * FROM failure_report_history WHERE run_id=? ORDER BY created_at, rowid",
                (run_id,),
            )
        ]

    def get_failure_report(self, run_id: str):
        row = self.db.fetch_one("SELECT * FROM failure_reports WHERE run_id=?", (run_id,))
        if not row:
            return None
        return FailureReport(
            id=row["id"],
            run_id=row["run_id"],
            failure_type=FailureType(row["failure_type"]),
            root_cause=row["root_cause"],
            detail=row["detail"],
            evidence_chunk_ids=self.db.loads(row["evidence_chunk_ids_json"]) or [],
            verifier_issue_ids=self.db.loads(row["verifier_issue_ids_json"]) or [],
            suggested_strategy=row["suggested_strategy"],
            confidence=row["confidence"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )
