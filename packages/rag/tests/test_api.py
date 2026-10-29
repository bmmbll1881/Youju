def test_health_and_document_upload_workflow(client):
    assert client.get("/health").json() == {"status": "ok"}
    kb_response = client.post("/v1/knowledge-bases", json={"name": "API KB"})
    assert kb_response.status_code == 200
    kb_id = kb_response.json()["id"]
    response = client.post(
        f"/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("notes.md", b"# Notes\ncontent", "text/markdown")},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    documents = client.get(f"/v1/knowledge-bases/{kb_id}/documents")
    assert documents.status_code == 200
    assert len(documents.json()) == 1


def test_upload_to_unknown_knowledge_base_returns_404(client):
    response = client.post(
        "/v1/knowledge-bases/kb_unknown/documents", files={"file": ("notes.txt", b"content")}
    )
    assert response.status_code == 404


def test_document_endpoints_publish_response_contracts(client):
    schema = client.get("/openapi.json").json()["paths"]
    post_schema = schema["/v1/knowledge-bases/{kb_id}/documents"]["post"]["responses"]["200"][
        "content"
    ]["application/json"]["schema"]
    get_schema = schema["/v1/knowledge-bases/{kb_id}/documents"]["get"]["responses"]["200"][
        "content"
    ]["application/json"]["schema"]
    assert post_schema["$ref"].endswith("UploadResponse")
    assert get_schema["items"]["$ref"].endswith("DocumentRead")
