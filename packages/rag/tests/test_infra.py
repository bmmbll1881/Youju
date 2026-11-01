"""基础设施层：配置、数据模型、ID、SQLite 迁移与运行记录。

这一层出错的表现都很隐蔽（阈值取错、列缺失、时间戳无时区），
所以用最小断言把不变量钉住，不在这里重复业务逻辑的验证。
"""

import asyncio
import sqlite3
from datetime import UTC

import pytest
from pydantic import ValidationError

from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.db import Database
from evidence_reflective_rag.ids import new_id, utc_now
from evidence_reflective_rag.models import (
    DeterministicEmbeddingClient,
    EmbeddingBackend,
    EmbeddingProviderUnavailable,
    ExtractiveAnswerClient,
    OpenAICompatibleEmbeddingClient,
    embedding_client_for_build,
    embedding_client_for_index,
)
from evidence_reflective_rag.retrieval import _cosine
from evidence_reflective_rag.schemas import Route


def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVE_TOP_K", "9")
    monkeypatch.setenv("RAG_ENABLE_RERANK", "false")
    settings = Settings()
    assert settings.retrieve_top_k == 9
    assert settings.enable_rerank is False
    assert settings.rrf_k == 60


def test_ollama_embedding_configuration_is_available():
    settings = Settings(
        embedding_provider="ollama",
        embedding_model="qwen3-embedding:4b",
        embedding_dimensions=2560,
        embedding_base_url="http://127.0.0.1:11434",
    )
    assert settings.embedding_provider == "ollama"
    assert settings.embedding_dimensions == 2560


def test_rrf_k_is_persisted_and_can_be_overridden(monkeypatch):
    monkeypatch.setenv("RAG_RRF_K", "75")
    settings = Settings()
    assert settings.rrf_k == 75
    assert settings.override(rrf_k=90).rrf_k == 90


def test_dotenv_is_read_as_utf8(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("RAG_DATA_DIR=数据目录\n", encoding="utf-8")
    assert Settings().data_dir.name == "数据目录"


def test_single_field_bounds_are_validated():
    with pytest.raises(ValidationError):
        Settings(port=65536)
    with pytest.raises(ValidationError):
        Settings(evidence_min_score=1.01)


def test_to_dict_and_override_return_json_safe_validated_configuration(tmp_path):
    settings = Settings(data_dir=tmp_path / "data")
    overridden = settings.override(port=9000, max_retrieval_rounds=1, max_reflection_rounds=0)
    assert overridden.port == 9000
    assert overridden.to_dict()["data_dir"] == str(tmp_path / "data")


@pytest.mark.parametrize(
    "settings",
    [
        {"retrieve_top_k": 0},
        {"max_retrieval_rounds": 3},
        {"max_retrieval_rounds": 1, "max_reflection_rounds": 1},
    ],
)
def test_invalid_budget_configuration_fails(settings):
    with pytest.raises(ValidationError):
        Settings(**settings)


def test_deterministic_embedding_is_stable_and_has_requested_dimension():
    client = DeterministicEmbeddingClient(5)
    first = asyncio.run(client.embed(["same text"]))
    second = asyncio.run(client.embed(["same text"]))
    assert first == second
    assert len(first[0]) == 5


def test_empty_text_embedding_is_a_zero_vector():
    assert asyncio.run(DeterministicEmbeddingClient(3).embed([""])) == [[0.0, 0.0, 0.0]]


def test_deterministic_embedding_ranks_overlapping_chinese_text_higher():
    client = DeterministicEmbeddingClient(384)
    query = "2025年第三季度营业收入和净利润是多少？"
    relevant = "2025年第三季度营业收入为100万元，净利润为20万元。"
    unrelated = "合同约定双方应在签署后履行各自义务。"
    query_vector, relevant_vector, unrelated_vector = asyncio.run(
        client.embed([query, relevant, unrelated])
    )

    assert _cosine(query_vector, relevant_vector) > 0.20
    assert _cosine(query_vector, relevant_vector) > _cosine(query_vector, unrelated_vector)


def test_deterministic_embedding_matches_whitespace_normalized_text():
    client = DeterministicEmbeddingClient(384)
    query, spaced_query = asyncio.run(
        client.embed(
            [
                "2025年第三季度营业收入为100万元",
                "2025 年第三季度 营业收入为 100 万元",
            ]
        )
    )

    assert _cosine(query, spaced_query) == pytest.approx(1.0)


def test_extractive_answer_drops_markdown_heading_from_chunk():
    from evidence_reflective_rag.schemas import (
        EvidenceSet,
        RetrievalHit,
        SourceLocation,
    )

    evidence = EvidenceSet(
        selected_chunk_ids=["chunk_1"],
        hits=[
            RetrievalHit(
                chunk_id="chunk_1",
                text="# Finance Report\n\nRevenue was 100 million yuan.",
                contextual_text="Finance Report",
                source=SourceLocation(document_id="doc_1"),
                dense_score=0.9,
                rank=1,
            )
        ],
    )

    answer = asyncio.run(ExtractiveAnswerClient().generate("revenue?", evidence))
    assert answer == "Revenue was 100 million yuan. [S1]"


def test_embedding_provider_failure_uses_deterministic_fallback(monkeypatch):
    fallback = DeterministicEmbeddingClient(4)
    client = OpenAICompatibleEmbeddingClient(4, api_key="configured", fallback=fallback)

    def fail(_texts):
        raise OSError("provider unavailable")

    monkeypatch.setattr(client, "_embed_remote", fail)
    assert asyncio.run(client.embed(["fallback text"])) == asyncio.run(
        fallback.embed(["fallback text"])
    )
    assert client.last_backend is EmbeddingBackend.DETERMINISTIC


def test_index_client_uses_recorded_deterministic_backend_even_when_api_is_configured():
    settings = Settings(embedding_api_key="configured")
    client = embedding_client_for_index(
        settings, {"embedding_backend": "deterministic", "embedding_dimensions": 5}
    )
    assert isinstance(client, DeterministicEmbeddingClient)
    assert client.dim == 5
    assert client.algorithm == DeterministicEmbeddingClient.LEGACY_ALGORITHM


def test_build_factory_can_select_offline_character_ngram_backend():
    settings = Settings(embedding_provider="deterministic", embedding_dimensions=17)
    client = embedding_client_for_build(settings)
    assert isinstance(client, DeterministicEmbeddingClient)
    assert client.dim == 17
    assert client.algorithm == DeterministicEmbeddingClient.ALGORITHM


def test_remote_index_client_never_falls_back_to_a_different_vector_space(monkeypatch):
    settings = Settings(embedding_api_key="configured", enable_embedding_cache=False)
    client = embedding_client_for_index(
        settings,
        {
            "embedding_backend": "openai-compatible",
            "embedding_dimensions": 5,
            "embedding_model": "provider-model",
            "embedding_base_url": "https://provider.example/v1",
        },
    )
    monkeypatch.setattr(client, "_embed_remote", lambda _: (_ for _ in ()).throw(OSError("down")))
    with pytest.raises(EmbeddingProviderUnavailable):
        asyncio.run(client.embed(["query"]))


def test_new_id_has_requested_prefix_and_is_unique():
    identifiers = {new_id("kb_") for _ in range(100)}
    assert len(identifiers) == 100
    assert all(value.startswith("kb_") for value in identifiers)


def test_utc_now_returns_timezone_aware_utc_datetime():
    value = utc_now()
    assert value.tzinfo == UTC
    assert value.isoformat().endswith("+00:00")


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


def test_run_trace_sequence_and_completion(container):
    knowledge_base = container.repository.create_knowledge_base("Finance")
    run = container.repository.create_run(knowledge_base.id, "Q3 revenue?")
    assert run.status == "running"
    assert [
        container.repository.append_trace(run.id, stage)
        for stage in ("query_received", "retrieval", "evidence_gate")
    ] == [1, 2, 3]
    container.repository.complete_run(run.id, Route.SUCCESS, "answer")
    saved = container.repository.get_run(run.id)
    assert saved.status == "completed"
    assert saved.route is Route.SUCCESS
    assert saved.answer == "answer"
    assert [item.sequence for item in container.repository.list_traces(run.id)] == [1, 2, 3]
