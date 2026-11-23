"""MCP wire protocol and HTTP adapter tests using controlled HTTP responses."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from youju.mcp_server import create_server


@pytest.mark.unit
async def test_mcp_initialize_tools_query_and_run_replay() -> None:
    query_payload = {
        "status": "success",
        "answer": "Answer [S1]",
        "citations": ["S1"],
        "evidence": [{"text": "Source"}],
        "route": "answer",
        "reason": None,
        "failure_type": None,
        "run_id": "run-1",
        "trace_id": "trace-1",
        "usage": {"input_tokens": 2},
    }
    run_payload = {
        "run_id": "run-1",
        "question": "Question",
        "route": "answer",
        "answer": "Answer [S1]",
        "citations": ["S1"],
        "evidence": [{"text": "Source"}],
        "failure_type": None,
        "reason": None,
        "trace_id": "trace-1",
        "latency_ms": 12,
    }
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v1/query":
            return httpx.Response(200, json=query_payload)
        return httpx.Response(200, json=run_payload)

    server = create_server("http://rag.test", "secret-key", transport=httpx.MockTransport(handle))
    async with create_connected_server_and_client_session(server) as session:
        initialized = await session.initialize()
        tools = await session.list_tools()
        assert initialized.serverInfo.name == "Youju Knowledge Base"
        assert {tool.name for tool in tools.tools} == {"query_knowledge", "get_query_run"}
        assert set(tools.tools[0].inputSchema["properties"]) == {
            "question",
            "knowledge_base_id",
        }
        assert set(tools.tools[1].inputSchema["properties"]) == {"run_id"}

        query_result = await session.call_tool(
            "query_knowledge", {"question": "Question", "knowledge_base_id": "kb-1"}
        )
        run_result = await session.call_tool("get_query_run", {"run_id": "run-1"})

    assert query_result.structuredContent == query_payload
    assert run_result.structuredContent == run_payload
    assert requests[0].headers["x-api-key"] == "secret-key"
    assert requests[0].read() == b'{"question":"Question","knowledge_base_id":"kb-1"}'
    assert requests[1].url.path == "/v1/runs/run-1"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            httpx.Response(401),
            {
                "status": "error",
                "reason": "RAG service returned HTTP 401",
                "failure_type": "http_error",
            },
        ),
        (
            httpx.Response(
                200,
                json={
                    "status": "abstain",
                    "reason": "no evidence",
                    "failure_type": "not_found",
                    "citations": [],
                    "evidence": [],
                    "run_id": "r",
                    "trace_id": "t",
                    "usage": {},
                },
            ),
            {
                "status": "abstain",
                "reason": "no evidence",
                "failure_type": "not_found",
                "citations": [],
                "evidence": [],
                "run_id": "r",
                "trace_id": "t",
                "usage": {},
            },
        ),
    ],
)
async def test_mcp_preserves_business_status_and_handles_http_errors(
    response: httpx.Response, expected: dict[str, Any]
) -> None:
    server = create_server(
        "http://rag.test",
        "secret-key",
        transport=httpx.MockTransport(lambda request: response),
    )
    async with create_connected_server_and_client_session(server) as session:
        await session.initialize()
        result = await session.call_tool(
            "query_knowledge", {"question": "Question", "knowledge_base_id": "kb-1"}
        )
    assert result.structuredContent == expected
    assert "secret-key" not in str(result.structuredContent)


@pytest.mark.unit
async def test_mcp_handles_http_timeout() -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout", request=request)

    server = create_server("http://rag.test", "secret-key", transport=httpx.MockTransport(timeout))
    async with create_connected_server_and_client_session(server) as session:
        await session.initialize()
        result = await session.call_tool(
            "query_knowledge", {"question": "Question", "knowledge_base_id": "kb-1"}
        )
    assert result.structuredContent == {
        "status": "error",
        "reason": "RAG service request timed out",
        "failure_type": "timeout",
    }
    assert "secret-key" not in str(result.structuredContent)
