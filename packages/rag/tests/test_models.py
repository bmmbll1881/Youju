import asyncio

import pytest

from evidence_reflective_rag.config import Settings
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
