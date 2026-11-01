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

    def get_knowledge_base(self, kb_id):
        r = self.db.fetch_one("SELECT * FROM knowledge_bases WHERE id=?", (kb_id,))
        if not r:
            return None
        return KnowledgeBase(
            id=r["id"],
            name=r["name"],
            created_at=datetime.fromisoformat(r["created_at"]),
            active_index_version_id=r["active_index_version_id"],
        )

    def find_knowledge_base_by_name(self, name):
        """Return the newest knowledge base with an exact name, if present."""
        r = self.db.fetch_one(
            "SELECT id FROM knowledge_bases WHERE name=? ORDER BY created_at DESC LIMIT 1",
            (name,),
        )
        return self.get_knowledge_base(r["id"]) if r else None

    def list_knowledge_bases(self):
        """Return every knowledge base in creation order."""
        return [
            self.get_knowledge_base(r["id"])
            for r in self.db.fetch_all("SELECT id FROM knowledge_bases ORDER BY created_at, id")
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

        Returns:
            删除统计；知识库不存在时返回 ``None``。
        """
        knowledge_base = self.get_knowledge_base(kb_id)
        if knowledge_base is None:
            return None

        stats = self.knowledge_base_stats(kb_id)
        documents = self.list_documents(kb_id)
        orphan_shas: list[str] = []
        for document in documents:
            remaining = self.db.fetch_one(
                "SELECT COUNT(*) AS n FROM documents WHERE content_sha256=? AND knowledge_base_id!=?",
                (document.content_sha256, kb_id),
            )["n"]
            if not remaining:
                orphan_shas.append(document.content_sha256)

        self.db.execute("DELETE FROM knowledge_bases WHERE id=?", (kb_id,))
        return {
            "id": kb_id,
            "name": knowledge_base.name,
            **stats,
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

    def get_index_version(self, index_id):
        r = self.db.fetch_one("SELECT * FROM index_versions WHERE id=?", (index_id,))
        if not r:
            return None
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

    def list_index_versions(self, kb_id):
        return [
            self.get_index_version(r["id"])
            for r in self.db.fetch_all(
                "SELECT id FROM index_versions WHERE knowledge_base_id=? ORDER BY created_at",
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

            rows = []
            for chunk in chunks:
                embedding = chunk["embedding"]
                if len(embedding) != expected_dim:
                    raise ValueError("chunk embedding dimension does not match index version")
                if chunk["source"].get("document_id") != chunk["document_id"]:
                    raise ValueError("chunk source document does not match chunk document")
                document = connection.execute(
                    "SELECT 1 FROM documents WHERE id=? AND knowledge_base_id=?",
                    (chunk["document_id"], version["knowledge_base_id"]),
                ).fetchone()
                if document is None:
                    raise ValueError("chunk document does not belong to index knowledge base")
                rows.append(
                    (
                        new_id("chk_"),
                        index_id,
                        chunk["document_id"],
                        chunk["ordinal"],
                        chunk["text"],
                        chunk["contextual_text"],
                        json.dumps(chunk["source"]),
                        json.dumps(embedding),
                        len(embedding),
                    )
                )
            connection.execute("DELETE FROM chunks WHERE index_version_id=?", (index_id,))
            connection.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)", rows)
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
        return Chunk(
            id=r["id"],
            index_version_id=r["index_version_id"],
            document_id=r["document_id"],
            ordinal=r["ordinal"],
            text=r["text"],
            contextual_text=r["contextual_text"],
            source=SourceLocation.model_validate(json.loads(r["source_json"])),
            embedding=json.loads(r["embedding"]),
        )

    def load_dense_chunks(self, index_id):
        return [
            self._chunk(r)
            for r in self.db.fetch_all(
                "SELECT * FROM chunks WHERE index_version_id=? ORDER BY ordinal",
                (index_id,),
            )
        ]

    def load_chunks_by_ids(self, ids):
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        return [
            self._chunk(r)
            for r in self.db.fetch_all(f"SELECT * FROM chunks WHERE id IN ({placeholders})", ids)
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
