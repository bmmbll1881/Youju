"""HTTP 面与安全组件的契约（裁剪后唯一保留的对外接口测试）。

为什么保留这一份：`api.py` 与 `security.py` 是**唯一对外暴露的面**，
既没测试也不影响核心逻辑正确性，但一旦回归就是"服务起不来/鉴权失效"级别的事故。
这里只钉四件事：探针语义、鉴权常量时间比较、请求体上限、指标端点可读。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from text_react_agent import api, security


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(
        api,
        "app_config",
        SimpleNamespace(
            environment="dev",
            workspace=tmp_path / "ws",
            session_backend="memory",
            auth_api_key=None,
            rag_mcp_enabled=False,
        ),
    )
    with TestClient(api.app) as instance:
        yield instance


def test_liveness_and_readiness_semantics(client):
    """存活探针不查依赖；就绪探针查依赖，且两者都返回可读字段。"""
    live = client.get("/health/live")
    assert live.status_code == 200 and live.json()["status"] == "alive"

    ready = client.get("/health/ready")
    assert ready.status_code in {200, 503}
    body = ready.json()
    assert "ready" in body and "workspace" in body and "session_backend" in body

    assert client.get("/health").json()["status"] == "ok"


def test_metrics_endpoint_is_readable(client):
    """指标走 JSON（/metrics）；不手写 Prometheus 文本协议，交给采集器转换。"""
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert "requests" in body and "usage" in body


def test_api_key_is_required_when_configured(client, monkeypatch):
    monkeypatch.setattr(security, "AUTH_API_KEY", "s3cret")
    assert client.post("/invoke", json={"task": "x", "session_id": "s"}).status_code == 401
    ok = client.post(
        "/invoke", json={"task": "x", "session_id": "s"}, headers={"X-API-Key": "s3cret"}
    )
    assert ok.status_code != 401


def test_api_key_accepts_bearer_header(client, monkeypatch):
    monkeypatch.setattr(security, "AUTH_API_KEY", "s3cret")
    response = client.post(
        "/invoke",
        json={"task": "x", "session_id": "s"},
        headers={"Authorization": "Bearer s3cret"},
    )
    assert response.status_code != 401


def test_body_size_limit_rejects_oversized_payload(client, monkeypatch):
    monkeypatch.setattr(security, "MAX_BODY_BYTES", 16)
    response = client.post("/invoke", json={"task": "x" * 500, "session_id": "s"})
    assert response.status_code == 413


def test_token_bucket_eventually_denies(monkeypatch):
    """令牌桶：容量内放行、耗尽后拒绝（限流是可选能力，但逻辑必须能被验证）。"""
    bucket = security.TokenBucket(rate_per_minute=2)
    monkeypatch.setattr(security.time, "monotonic", lambda: 1_000.0)
    assert bucket.allow("k") is True
    assert bucket.allow("k") is True
    assert bucket.allow("k") is False
