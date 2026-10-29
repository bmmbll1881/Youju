import asyncio

import pytest

from evidence_reflective_rag.schemas import IndexStatus


def _chunk(document_id: str, text: str) -> dict:
    return {
        "document_id": document_id,
        "ordinal": 0,
        "text": text,
        "contextual_text": "Document: test.md | Section: Untitled",
        "source": {"document_id": document_id, "start": 0, "end": len(text), "section": None},
        "embedding": [0.1, 0.2],
    }


def test_index_version_round_trips_manifest_and_inactive_status(container):
    kb = container.repository.create_knowledge_base("Index")
    version_id = container.repository.create_index_version(
        kb.id, {"embedding_dimensions": 2}, [{"document_id": "doc_1", "chunk_count": 1}], 1
    )
    container.repository.update_index_status(version_id, IndexStatus.INACTIVE)
    version = container.repository.get_index_version(version_id)
    assert version.status is IndexStatus.INACTIVE
    assert version.document_manifest == [{"document_id": "doc_1", "chunk_count": 1}]


def test_replace_index_chunks_replaces_existing_rows(container):
    kb = container.repository.create_knowledge_base("Index")
    document = container.ingestion.accept_upload(kb.id, "test.md", b"one")
    version_id = container.repository.create_index_version(
        kb.id, {"embedding_dimensions": 2}, [], 0
    )
    container.repository.replace_index_chunks(version_id, [_chunk(document.id, "old")])
    container.repository.replace_index_chunks(version_id, [_chunk(document.id, "new")])
    assert [chunk.text for chunk in container.repository.load_dense_chunks(version_id)] == ["new"]


def test_active_index_chunks_are_immutable(container):
    kb = container.repository.create_knowledge_base("Immutable")
    document = container.ingestion.accept_upload(kb.id, "test.md", b"one")
    version_id = container.repository.create_index_version(
        kb.id, {"embedding_dimensions": 2}, [], 0
    )
    container.repository.replace_index_chunks(version_id, [_chunk(document.id, "original")])
    container.repository.activate_index_version(version_id, kb.id)
    with pytest.raises(ValueError, match="only building"):
        container.repository.replace_index_chunks(version_id, [_chunk(document.id, "changed")])
    assert [chunk.text for chunk in container.repository.load_dense_chunks(version_id)] == [
        "original"
    ]


def test_replace_index_chunks_rejects_wrong_dimension_and_document_ownership(container):
    first = container.repository.create_knowledge_base("First")
    second = container.repository.create_knowledge_base("Second")
    first_doc = container.ingestion.accept_upload(first.id, "first.md", b"one")
    second_doc = container.ingestion.accept_upload(second.id, "second.md", b"two")
    version_id = container.repository.create_index_version(
        first.id, {"embedding_dimensions": 2}, [], 0
    )
    wrong_dimension = _chunk(first_doc.id, "bad") | {"embedding": [0.1]}
    with pytest.raises(ValueError, match="dimension"):
        container.repository.replace_index_chunks(version_id, [wrong_dimension])
    with pytest.raises(ValueError, match="does not belong"):
        container.repository.replace_index_chunks(version_id, [_chunk(second_doc.id, "wrong KB")])
    assert container.repository.load_dense_chunks(version_id) == []


def test_activation_rejects_version_from_another_knowledge_base(container):
    first = container.repository.create_knowledge_base("First")
    second = container.repository.create_knowledge_base("Second")
    version_id = container.repository.create_index_version(first.id, {}, [], 0)
    with pytest.raises(ValueError, match="does not belong"):
        container.repository.activate_index_version(version_id, second.id)
    assert container.repository.resolve_active_index(second.id) is None
    assert container.repository.get_index_version(version_id).status is IndexStatus.BUILDING


def test_v1_v2_activation_keeps_old_version_queryable(container):
    kb = container.repository.create_knowledge_base("Versions")
    container.ingestion.accept_upload(kb.id, "first.md", b"# One\nfirst content")
    v1 = asyncio.run(container.ingestion.build_index(kb.id))
    v1_chunks = container.repository.load_dense_chunks(v1)

    container.ingestion.accept_upload(kb.id, "second.md", b"# Two\nsecond content")
    v2 = asyncio.run(container.ingestion.build_index(kb.id))

    assert container.repository.resolve_active_index(kb.id) == v2
    assert container.repository.get_index_version(v1).status is IndexStatus.INACTIVE
    assert container.repository.get_index_version(v2).status is IndexStatus.ACTIVE
    assert [chunk.text for chunk in container.repository.load_dense_chunks(v1)] == [
        chunk.text for chunk in v1_chunks
    ]
    assert len(container.repository.load_dense_chunks(v2)) > len(v1_chunks)


def test_index_build_api_builds_and_activates_index(client, container):
    kb = container.repository.create_knowledge_base("API")
    container.ingestion.accept_upload(kb.id, "api.md", b"# API\nindex content")
    response = client.post(f"/v1/knowledge-bases/{kb.id}/index-builds")
    assert response.status_code == 200
    version_id = response.json()["index_version_id"]
    assert container.repository.resolve_active_index(kb.id) == version_id
    assert container.repository.get_index_version(version_id).status is IndexStatus.ACTIVE


def test_index_build_records_effective_embedding_backend(container):
    kb = container.repository.create_knowledge_base("Provenance")
    container.ingestion.accept_upload(kb.id, "source.md", b"# Source\ncontent")
    version_id = asyncio.run(container.ingestion.build_index(kb.id))
    config = container.repository.get_index_version(version_id).config
    assert config["embedding_backend"] == "deterministic"
    assert config["embedding_dimensions"] == container.settings.embedding_dimensions
    assert config["embedding_model"] == container.settings.embedding_model
    assert config["embedding_base_url"] == container.settings.embedding_base_url.rstrip("/")
    assert config["embedding_algorithm"] == "char-ngram-v1"
