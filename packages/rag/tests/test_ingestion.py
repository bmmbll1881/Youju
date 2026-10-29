import hashlib

from evidence_reflective_rag.schemas import DocumentStatus


def test_object_store_reuses_content_and_round_trips_bytes(container):
    content = b"same content"
    first_path, first_hash = container.object_store.put(content)
    second_path, second_hash = container.object_store.put(content)
    assert first_path == second_path
    assert first_hash == second_hash == hashlib.sha256(content).hexdigest()
    assert container.object_store.read(first_hash) == content


def test_upload_parses_document_and_persists_artifact(container):
    kb = container.repository.create_knowledge_base("Manuals")
    document = container.ingestion.accept_upload(
        kb.id, "guide.md", b"# Setup\nInstall the package."
    )
    artifact = container.object_store.artifact_path(document.id)
    assert document.status is DocumentStatus.READY
    assert container.repository.get_document(document.id).status is DocumentStatus.READY
    assert artifact.exists()
    assert '"title": "Setup"' in artifact.read_text(encoding="utf-8")
