import sqlite3

import pytest

from evidence_reflective_rag.db import Database


def test_initialize_is_idempotent_and_enables_foreign_keys(tmp_path):
    database = Database(tmp_path)
    database.initialize()
    database.initialize()
    with database.connect() as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO documents (id, knowledge_base_id, filename, content_sha256, object_path, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    "doc_missing",
                    "kb_missing",
                    "x.txt",
                    "a",
                    "x",
                    "pending",
                    "2026-01-01T00:00:00+00:00",
                ),
            )


def test_connection_context_manager_closes_sqlite_handle(tmp_path):
    database = Database(tmp_path)
    with database.connect() as connection:
        connection.execute("SELECT 1").fetchone()

    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")


def test_failed_transaction_rolls_back_all_writes(tmp_path):
    database = Database(tmp_path)
    database.initialize()
    connection = database.transaction()
    try:
        connection.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, active_index_version_id) VALUES (?, ?, ?, ?)",
            ("kb_rollback", "rollback", "2026-01-01T00:00:00+00:00", None),
        )
        connection.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, active_index_version_id) VALUES (?, ?, ?, ?)",
            ("kb_rollback", "duplicate", "x", None),
        )
        connection.commit()
    except sqlite3.IntegrityError:
        connection.rollback()
    finally:
        connection.close()
    assert (
        database.fetch_one("SELECT id FROM knowledge_bases WHERE id = ?", ("kb_rollback",)) is None
    )
