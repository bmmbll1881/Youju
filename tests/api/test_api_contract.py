"""API 契约测试：OpenAPI、状态码、探针、原件回取、限流与 trace 透传。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, Counter

from tests.conftest import SAMPLE_DOCUMENT
from tests.support import make_client, make_settings, unique
from youju.api.app import app

pytestmark = pytest.mark.api


def test_request_metrics_use_route_templates(monkeypatch):
    requests = Counter(
        "test_requests", "HTTP requests", ("route", "status"), registry=CollectorRegistry()
    )
    monkeypatch.setattr("youju.api.app.REQUESTS", requests)
    client = TestClient(app)
    try:
        for run_id in (
            "00000000-0000-0000-0000-000000000001",
            "00000000-0000-0000-0000-000000000002",
        ):
            assert client.get(f"/v1/runs/{run_id}").status_code == 401
        assert client.get("/missing-one").status_code == 404
        assert client.get("/missing-two").status_code == 404
        assert client.get("/health/live").status_code == 200
    finally:
        client.close()

    totals = {
        (sample.labels["route"], sample.labels["status"]): sample.value
        for metric in requests.collect()
        for sample in metric.samples
        if sample.name == "test_requests_total"
    }
    assert totals == {
        ("/v1/runs/{run_id}", "401"): 2,
        ("unmatched", "404"): 2,
        ("/health/live", "200"): 1,
    }


async def test_openapi_contract_and_probes(ingested):
    with make_client(make_settings()) as client:
        spec = client.get("/openapi.json")
        assert spec.status_code == 200
        paths = spec.json()["paths"]
        assert {
            "/v1/query",
            "/v1/knowledge-bases",
            "/v1/knowledge-bases/{kb_id}/documents",
            "/v1/documents/{document_id}/content",
            "/v1/runs/{run_id}",
        } <= set(paths)
        assert spec.json()["info"]["title"]

        live = client.get("/health/live")
        assert live.status_code == 200 and live.json()["status"] == "alive"
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["dependencies"] == {"postgres": True, "redis": True}

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert b"youju_requests_total" in metrics.content


async def test_missing_or_wrong_api_key_is_401(ingested):
    with make_client(make_settings()) as client:
        payload = {"question": "营业收入", "knowledge_base_id": ingested["kb_id"]}
        assert client.post("/v1/query", json=payload).status_code == 401
        assert (
            client.post("/v1/query", json=payload, headers={"X-API-Key": "wrong"}).status_code
            == 401
        )


async def test_create_knowledge_base_201_and_unknown_run_404(tenant):
    with make_client(make_settings()) as client:
        headers = {"X-API-Key": tenant.api_key}
        created = client.post("/v1/knowledge-bases", json={"name": unique("kb")}, headers=headers)
        assert created.status_code == 201
        assert created.json()["knowledge_base_id"]
        assert (
            client.get("/v1/runs/00000000-0000-0000-0000-000000000000", headers=headers).status_code
            == 404
        )


async def test_query_contract_and_run_replay(ingested, tenant):
    headers = {"X-API-Key": tenant.api_key, "X-Trace-Id": "api-trace-1"}
    with make_client(make_settings()) as client:
        response = client.post(
            "/v1/query",
            json={
                "question": "2025 年第三季度营业收入是多少？",
                "knowledge_base_id": ingested["kb_id"],
            },
            headers=headers,
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "success"
        assert body["answer"] and body["citations"]
        assert body["evidence"][0]["source"]["document_id"]
        assert response.headers["X-Trace-Id"] == "api-trace-1"

        replay = client.get(f"/v1/runs/{body['run_id']}", headers=headers)
        assert replay.status_code == 200
        assert replay.json()["question"] == "2025 年第三季度营业收入是多少？"
        assert replay.json()["trace_id"] == "api-trace-1"


async def test_original_download_and_cross_tenant_404(ingested, tenant, store):
    headers = {"X-API-Key": tenant.api_key}
    with make_client(make_settings()) as client:
        response = client.get(f"/v1/documents/{ingested['document_id']}/content", headers=headers)
        assert response.status_code == 200
        assert response.content == SAMPLE_DOCUMENT.encode("utf-8")
        assert response.headers["X-Content-Sha256"] == ingested["content_sha256"]
        assert "report.md" in response.headers["Content-Disposition"]
        assert client.get(f"/v1/documents/{ingested['document_id']}/content").status_code == 401

    other_key = unique("other-key")
    await store.bootstrap(unique("other"), other_key)
    with make_client(make_settings()) as client:
        assert (
            client.get(
                f"/v1/documents/{ingested['document_id']}/content",
                headers={"X-API-Key": other_key},
            ).status_code
            == 404
        )


async def test_upload_over_limit_is_413(ingested, tenant):
    with make_client(make_settings(max_upload_bytes=5)) as client:
        response = client.post(
            f"/v1/knowledge-bases/{ingested['kb_id']}/documents",
            headers={"X-API-Key": tenant.api_key},
            files={"file": ("big.md", b"0123456789", "text/markdown")},
        )
        assert response.status_code == 413


async def test_rate_limit_returns_429(ingested, tenant):
    headers = {"X-API-Key": tenant.api_key}
    payload = {"question": "营业收入是多少？", "knowledge_base_id": ingested["kb_id"]}
    with make_client(make_settings(rate_limit_per_minute=1)) as client:
        first = client.post("/v1/query", json=payload, headers=headers)
        assert first.status_code == 200
        second = client.post("/v1/query", json=payload, headers=headers)
        assert second.status_code == 429
        assert second.headers["Retry-After"] == "60"


async def test_upload_indexes_synchronously(ingested, tenant):
    """同步导入：返回 200 时原件与索引都已可用。"""
    content = "# 新文档\n\n2026 年第一季度营业收入为 200 万元。\n".encode()
    headers = {"X-API-Key": tenant.api_key}
    with make_client(make_settings()) as client:
        response = client.post(
            f"/v1/knowledge-bases/{ingested['kb_id']}/documents",
            headers=headers,
            files={"file": ("new.md", content, "text/markdown")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["mode"] == "incremental"
        assert body["chunk_count"] > 0
        assert body["stored_bytes"] == len(content)
        raw = client.get(f"/v1/documents/{body['document_id']}/content", headers=headers)
        assert raw.status_code == 200 and raw.content == content
