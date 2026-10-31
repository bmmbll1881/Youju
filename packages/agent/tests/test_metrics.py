"""运行指标：计数、状态码分桶、延迟分位、错误分类。

指标本身也要有测试：算错的 p95 或永远为 0 的 in_flight 比没有指标更糟——
排障时会把人带偏。
"""

from fastapi.testclient import TestClient

import api
from metrics import Metrics


def test_counts_requests_by_route_and_status_class():
    metrics = Metrics()
    metrics.begin()
    metrics.finish("/invoke", 200, 12.0)
    metrics.begin()
    metrics.finish("/invoke", 502, 30.0)
    metrics.begin()
    metrics.finish("/health", 200, 1.0)

    snapshot = metrics.snapshot()
    rows = {(row["route"], row["status"]): row["count"] for row in snapshot["requests"]}
    assert rows[("/invoke", 200)] == 1
    assert rows[("/invoke", 502)] == 1
    assert rows[("/health", 200)] == 1
    assert snapshot["requests_total"] == 3
    classes = {(row["route"], row["status"]): row["class"] for row in snapshot["requests"]}
    assert classes[("/invoke", 502)] == "5xx"


def test_in_flight_returns_to_zero():
    metrics = Metrics()
    metrics.begin()
    metrics.begin()
    assert metrics.snapshot()["in_flight"] == 2
    metrics.finish("/invoke", 200, 5.0)
    metrics.finish("/invoke", 200, 5.0)
    assert metrics.snapshot()["in_flight"] == 0


def test_in_flight_never_goes_negative():
    """finish 没有配对的 begin 时（例如异常路径重复上报）不能出现负数。"""
    metrics = Metrics()
    metrics.finish("/invoke", 500, 1.0)
    assert metrics.snapshot()["in_flight"] == 0


def test_latency_percentiles_are_ordered_and_bounded():
    metrics = Metrics()
    for value in range(1, 101):
        metrics.begin()
        metrics.finish("/invoke", 200, float(value))

    latency = metrics.snapshot()["latency_ms"]["/invoke"]
    assert latency["p50"] <= latency["p95"] <= latency["p99"] <= latency["max"]
    assert latency["max"] == 100.0
    assert latency["samples"] == 100


def test_latency_samples_are_capped():
    """长跑进程不能让延迟样本无限增长。"""
    metrics = Metrics(max_samples=10)
    for value in range(50):
        metrics.begin()
        metrics.finish("/invoke", 200, float(value))
    assert metrics.snapshot()["latency_ms"]["/invoke"]["samples"] == 10


def test_error_kinds_are_aggregated():
    metrics = Metrics()
    metrics.note_error("502:LLM 鉴权失败")
    metrics.note_error("502:LLM 鉴权失败")
    metrics.note_error("503:网络不可达")
    assert metrics.snapshot()["error_kinds"] == {"502:LLM 鉴权失败": 2, "503:网络不可达": 1}


def test_metric_route_normalises_paths_to_keep_cardinality_bounded():
    assert api._metric_route("/metrics") is None
    assert api._metric_route("/v1/chat/completions") == "/v1/*"
    assert api._metric_route("/invoke") == "/invoke"
    assert api._metric_route("/some/unknown/path") == "other"


def test_error_kind_is_stable_for_similar_messages():
    first = api._error_kind(502, "LLM 鉴权失败（HTTP 401）：DEEPSEEK_API_KEY 无效或无权限")
    second = api._error_kind(502, "LLM 鉴权失败（HTTP 403）：另一个原因")
    assert first == second == "502:LLM 鉴权失败"


def test_metrics_endpoint_reports_config_and_skips_itself():
    with TestClient(api.app) as client:
        client.get("/health")
        snapshot = client.get("/metrics").json()
        second = client.get("/metrics").json()

    assert snapshot["config"]["session_backend"] in {"memory", "sqlite", "redis"}
    assert {"uptime_seconds", "requests_total", "latency_ms", "error_kinds"} <= set(snapshot)
    # /metrics 自身不计数，否则每看一次就污染一次
    assert second["requests_total"] == snapshot["requests_total"]
    assert all(row["route"] != "/metrics" for row in second["requests"])


def test_knowledge_outcomes_are_counted_with_normalised_reasons():
    """知识库侧结果进指标：路由分布、失败类型、拒答原因。"""
    metrics = Metrics()
    metrics.note_knowledge("success")
    metrics.note_knowledge(
        "abstain",
        failure_type="insufficient_coverage",
        reason="requested time constraints are missing from the retrieved evidence: 2024, Q1",
    )
    metrics.note_knowledge(
        "abstain",
        failure_type="insufficient_coverage",
        reason="requested time constraints are missing from the retrieved evidence: 2025, Q2",
    )

    snapshot = metrics.snapshot()
    knowledge = snapshot["knowledge"]
    assert knowledge["queries"] == 3
    assert knowledge["by_status"] == {"abstain": 2, "success": 1}
    assert knowledge["by_failure_type"] == {"insufficient_coverage": 2}
    # 原因里的数字被归一（#），否则基数会随语料无限增长
    assert len(knowledge["by_reason"]) == 1
    assert "#" in next(iter(knowledge["by_reason"]))
