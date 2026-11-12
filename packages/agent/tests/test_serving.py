"""服务层：MCP 知识库桥接、运行指标、事件日志、配置。

关注对外契约：知识库返回如何进入 observation 与事件流、
指标怎么计数（含拒答原因）、配置项在非法输入下的行为。
"""

import asyncio
import json
import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from text_react_agent import agent, api, knowledge_backend, tool_dispatch
from text_react_agent.budget import BudgetExceeded
from text_react_agent.config import Config
from text_react_agent.knowledge_backend import McpKnowledgeBackend, StubKnowledgeBackend
from text_react_agent.logger import log_event, set_sensitive_debug
from text_react_agent.mcp_client import McpToolError
from text_react_agent.metrics import Metrics

SUCCESS_PAYLOAD = {
    "status": "success",
    "knowledge_base": "contract",
    "answer": "任一方提前终止合同，应按照合同约定承担违约责任。 [S1]",
    "citations": ["S1"],
    "route": "success",
    "run_id": "run_ok",
    "failure_type": None,
}

ABSTAIN_PAYLOAD = {
    "status": "abstain",
    "knowledge_base": "contract",
    "answer": None,
    "citations": [],
    "route": "abstain",
    "run_id": "run_abstain",
    "failure_type": "insufficient_coverage",
}


class FakeBudget:
    """最小预算替身，避免依赖 Redis。"""

    def __init__(self, limit: int = 10):
        self.limit = limit
        self.max_steps = limit
        self.current = 0

    def consume(self) -> int:
        self.current += 1
        if self.current > self.limit:
            raise BudgetExceeded("budget exhausted")
        return self.current

    def load_history(self) -> list:
        return []

    def save_history(self, messages) -> None:
        pass

    def acquire_lock(self) -> None:
        pass

    def release_lock(self) -> None:
        pass


async def _run_with_backend(
    backend, *, final: str = "Final Answer: done"
) -> tuple[str, list, list]:
    """用给定 backend 跑一次「先查知识库再作答」的任务。"""
    knowledge_backend.set_backend(backend)
    observations: list[str] = []
    events: list[tuple[str, dict]] = []

    async def llm(messages, _skill=None, _session="", _step=None):
        observations.append(messages[-1]["content"])
        if len(observations) == 1:
            return 'Action: knowledge_search\nAction Input: {"question": "违约金多少"}'
        return final

    async def on_event(event: str, data: dict) -> None:
        events.append((event, data))

    try:
        answer = await agent.run_agent(
            "kb", "s", max_steps=3, llm_call=llm, on_event=on_event, budget=FakeBudget()
        )
    finally:
        knowledge_backend.set_backend(None)
    return answer, observations, events


# ---------------------------------------------------------------- 约束注入


@pytest.mark.asyncio
async def test_abstain_injects_runtime_constraint():
    answer, observations, _ = await _run_with_backend(StubKnowledgeBackend(ABSTAIN_PAYLOAD))

    observation = observations[1]
    assert "[系统约束]" in observation
    assert "不得基于常识或推测补充答案" in observation
    assert "run_abstain" in observation
    assert answer == "done"


@pytest.mark.asyncio
async def test_success_has_no_constraint():
    _, observations, _ = await _run_with_backend(StubKnowledgeBackend(SUCCESS_PAYLOAD))

    observation = observations[1]
    assert "[系统约束]" not in observation
    assert "[S1]" in observation


@pytest.mark.asyncio
async def test_disabled_backend_injects_disabled_constraint():
    _, observations, _ = await _run_with_backend(None)

    assert '"status": "disabled"' in observations[1]
    assert "知识库工具未启用" in observations[1]


@pytest.mark.parametrize(
    ("status", "keyword"),
    [
        ("clarify", "先向用户确认"),
        ("verification_failed", "未通过校验"),
        ("error", "如实说明原因"),
    ],
)
def test_every_non_success_status_has_constraint(status, keyword):
    note = tool_dispatch.constraint_for({"status": status})

    assert note.startswith("[系统约束]")
    assert keyword in note


def test_success_and_non_dict_have_no_constraint():
    assert tool_dispatch.constraint_for({"status": "success"}) == ""
    assert tool_dispatch.constraint_for("plain text") == ""


# ---------------------------------------------------------------- SSE 事件


@pytest.mark.asyncio
async def test_knowledge_result_event_carries_trace_fields():
    _, _, events = await _run_with_backend(StubKnowledgeBackend(SUCCESS_PAYLOAD))

    payload = next(data for event, data in events if event == "knowledge_result")
    assert payload == {
        "knowledge_base": "contract",
        "status": "success",
        "route": "success",
        "run_id": "run_ok",
        "citations": ["S1"],
        "failure_type": None,
        "reason": None,
    }


@pytest.mark.asyncio
async def test_knowledge_result_event_carries_the_failure_reason():
    """拒答时事件要带**具体原因**：用户要知道缺什么，而不是"证据不足"。"""
    payload = dict(ABSTAIN_PAYLOAD)
    payload["reason"] = "no evidence for 研发费用 on 第三季度"
    _, _, events = await _run_with_backend(StubKnowledgeBackend(payload))

    data = next(item for event, item in events if event == "knowledge_result")
    assert data["reason"] == "no evidence for 研发费用 on 第三季度"


@pytest.mark.asyncio
async def test_tool_error_emits_no_knowledge_result():
    _, _, events = await _run_with_backend(StubKnowledgeBackend(McpToolError("boom")))

    assert any(event == "tool_error" for event, _ in events)
    assert not any(event == "knowledge_result" for event, _ in events)


# ---------------------------------------------------------------- 错误与超时


@pytest.mark.asyncio
async def test_mcp_tool_error_becomes_observation():
    _, observations, _ = await _run_with_backend(StubKnowledgeBackend(McpToolError("server down")))

    assert "工具调用错误" in observations[1]
    assert "server down" in observations[1]


@pytest.mark.asyncio
async def test_mcp_timeout_uses_dedicated_budget(monkeypatch):
    """MCP 工具走 RAG_MCP_TOOL_TIMEOUT，而不是本地 TOOL_TIMEOUT。"""
    monkeypatch.setattr(agent, "RAG_MCP_TOOL_TIMEOUT", 0.01)
    monkeypatch.setattr(agent, "TOOL_TIMEOUT", 30.0)
    backend = StubKnowledgeBackend(SUCCESS_PAYLOAD, delay=0.2)

    _, observations, _ = await _run_with_backend(backend)

    assert "工具调用超时" in observations[1]


# ---------------------------------------------------------------- API 生命周期


def test_health_reports_disabled_when_mcp_off(monkeypatch):
    monkeypatch.setattr(api, "RAG_MCP_ENABLED", False)

    with TestClient(api.app) as client:
        response = client.get("/health")

    assert response.json() == {"status": "ok", "mcp": "disabled"}
    assert knowledge_backend.get_backend().__class__.__name__ == "NullKnowledgeBackend"


def test_lifespan_starts_and_closes_backend(monkeypatch):
    class FakeClient:
        def __init__(self) -> None:
            self.started = False
            self.closed = False

        async def start(self) -> None:
            self.started = True

        async def close(self) -> None:
            self.closed = True

        async def call_tool(self, name, arguments, *, timeout=60):
            return {"status": "success", "answer": "ok"}

    fake = FakeClient()
    monkeypatch.setattr(api, "RAG_MCP_ENABLED", True)
    monkeypatch.setattr(api, "client_from_config", lambda settings: fake)

    with TestClient(api.app) as client:
        assert client.get("/health").json()["mcp"] == "ready"
        assert fake.started
        assert isinstance(knowledge_backend.get_backend(), McpKnowledgeBackend)

    assert fake.closed
    assert knowledge_backend.get_backend().__class__.__name__ == "NullKnowledgeBackend"


def test_lifespan_degrades_when_mcp_startup_fails(monkeypatch):
    """MCP 起不来时服务照常存活，health 明确报告 error。"""
    monkeypatch.setattr(api, "RAG_MCP_ENABLED", True)

    def boom(settings):
        raise RuntimeError("python 路径不存在")

    monkeypatch.setattr(api, "client_from_config", boom)

    with TestClient(api.app) as client:
        body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["mcp"].startswith("error:")
    assert "python 路径不存在" in body["mcp"]


# ---------------------------------------------------------------- 真集成（默认跳过）


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RAG_INTEGRATION") != "1",
    reason="设置 RAG_INTEGRATION=1 才启动真实 MCP 子进程",
)
def test_real_mcp_matches_shared_case_file():
    """真实 stdio 子进程 + 两端共用的 cases.json：答案事实与引用必须一致。"""
    import re
    from pathlib import Path

    from text_react_agent import config as settings
    from text_react_agent.mcp_client import client_from_config

    project = settings.RAG_MCP_PROJECT
    assert project is not None
    cases_path = Path(project) / "demo" / "cases.json"
    if not cases_path.exists():
        pytest.skip(f"缺少共用用例文件：{cases_path}")

    payload_cases = json.loads(cases_path.read_text(encoding="utf-8"))["cases"]
    case = next(item for item in payload_cases if item["id"] == "finance_revenue")

    client = client_from_config(settings.config)

    async def call() -> dict:
        await client.start()
        try:
            return await client.call_tool(
                "knowledge_search",
                {"question": case["question"], "knowledge_base": case["knowledge_base"]},
                timeout=settings.RAG_MCP_TOOL_TIMEOUT,
            )
        finally:
            await client.close()

    payload = asyncio.run(call())

    assert payload["status"] == case["expected_route"]
    expected_fragment = re.sub(r"\s*\[S\d+\]", "", case["expected_answer"]).strip()
    assert expected_fragment in re.sub(r"\s*\[S\d+\]", "", payload["answer"]).strip()
    assert payload["citations"] == case["expected_citations"]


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


def test_log_event_emits_one_json_object(capsys):
    log_event("tool_called", "session-1", step="read", attempt=2)

    entry = json.loads(capsys.readouterr().out)
    assert entry["event"] == "tool_called"
    assert entry["session_id"] == "session-1"
    assert entry["step"] == "read"
    assert entry["attempt"] == 2
    assert "timestamp" in entry


def test_log_event_redacts_sensitive_values(capsys):
    set_sensitive_debug(False)
    log_event("request", "session-1", api_key="secret", access_token="token", content="private")

    entry = json.loads(capsys.readouterr().out)
    assert entry["api_key"] == "[REDACTED]"
    assert entry["access_token"] == "[REDACTED]"
    assert "private" not in entry["content"]


def test_from_env_reads_explicit_values(monkeypatch, tmp_path):
    monkeypatch.setenv("CHAT_URL", "https://example.test/chat")
    monkeypatch.setenv("MAX_STEPS", "3")
    monkeypatch.setenv("WORKSPACE", str(tmp_path))

    config = Config.from_env()

    assert config.chat_url == "https://example.test/chat"
    assert config.max_steps == 3
    assert config.workspace == tmp_path.resolve()


def test_from_env_uses_defaults(monkeypatch):
    monkeypatch.setenv("CHAT_URL", "https://example.test/chat")
    monkeypatch.delenv("MAX_STEPS", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    config = Config.from_env()

    assert config.max_steps == 10
    assert config.llm_model == "deepseek-chat"


def test_from_env_requires_chat_url(monkeypatch):
    monkeypatch.delenv("CHAT_URL", raising=False)

    with pytest.raises(ValueError, match="CHAT_URL"):
        Config.from_env()


# ---------------------------------------------------------------- OpenAI 兼容层


def test_last_user_message_wins_and_falls_back_to_any_content():
    """取最后一条用户消息；没有用户角色时退到最后一条非空消息。"""
    from text_react_agent.openai_compat import ChatMessage, _last_user_text

    messages = [
        ChatMessage(role="system", content="系统提示"),
        ChatMessage(role="user", content="第一个问题"),
        ChatMessage(role="assistant", content="回答"),
        ChatMessage(role="user", content="  第二个问题  "),
    ]
    assert _last_user_text(messages) == "第二个问题"
    assert _last_user_text([ChatMessage(role="assistant", content="只有回答")]) == "只有回答"
    assert _last_user_text([ChatMessage(role="user", content="   ")]) == ""


def test_session_id_prefers_body_then_header_then_random():
    """会话 id：请求体 user > X-Session-Id 头 > 随机生成。"""
    from text_react_agent.openai_compat import ChatCompletionRequest, ChatMessage, _resolve_session

    request_with_header = SimpleNamespace(headers={"X-Session-Id": "header-session"})
    body = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="hi")], user="body-session"
    )
    assert _resolve_session(request_with_header, body) == "body-session"

    anonymous = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")])
    assert _resolve_session(request_with_header, anonymous) == "header-session"

    bare_request = SimpleNamespace(headers={})
    generated = _resolve_session(bare_request, anonymous)
    assert generated.startswith("oa-")
    assert len(generated) == len("oa-") + 12


def test_stream_chunk_shape_matches_the_openai_contract():
    """流式 chunk 必须是 choices[0].delta 形状，usage 与自定义字段在顶层。"""
    from text_react_agent.openai_compat import _chunk_payload

    chunk = _chunk_payload(
        "chatcmpl-x",
        "model-x",
        1700000000,
        {"content": "你"},
        extra={"knowledge_base": "contract"},
        usage={"total_tokens": 3},
    )

    assert chunk["object"].endswith("chunk")
    assert chunk["choices"][0]["delta"] == {"content": "你"}
    assert chunk["choices"][0]["finish_reason"] is None
    assert chunk["usage"] == {"total_tokens": 3}
    assert chunk["react_agent"] == {"knowledge_base": "contract"}

    finish = _chunk_payload("chatcmpl-x", "model-x", 1700000000, {}, finish_reason="stop")
    assert finish["choices"][0]["finish_reason"] == "stop"
    assert "usage" not in finish and "react_agent" not in finish


def test_usage_snapshot_is_reshaped_for_openai_clients():
    from text_react_agent.openai_compat import _openai_usage

    assert _openai_usage({"prompt_tokens": 10, "completion_tokens": 5}) == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    assert _openai_usage({}) == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
