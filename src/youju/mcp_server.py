"""stdio MCP adapter for the existing Youju query and run HTTP endpoints."""

from __future__ import annotations

import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP


def create_server(
    base_url: str,
    api_key: str,
    *,
    timeout: float = 30.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastMCP:
    server = FastMCP("Youju Knowledge Base")

    async def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(
                base_url=base_url.rstrip("/"),
                headers={"X-API-Key": api_key},
                timeout=timeout,
                transport=transport,
            ) as client:
                response = await client.request(method, path, **kwargs)
            if response.is_success:
                return response.json()
            return {
                "status": "error",
                "reason": f"RAG service returned HTTP {response.status_code}",
                "failure_type": "http_error",
            }
        except httpx.TimeoutException:
            return {
                "status": "error",
                "reason": "RAG service request timed out",
                "failure_type": "timeout",
            }
        except httpx.HTTPError:
            return {
                "status": "error",
                "reason": "RAG service request failed",
                "failure_type": "http_error",
            }

    @server.tool()
    async def query_knowledge(question: str, knowledge_base_id: str) -> dict[str, Any]:
        """Query a knowledge base and return its answer, citations, evidence, and trace."""
        return await request(
            "POST",
            "/v1/query",
            json={"question": question, "knowledge_base_id": knowledge_base_id},
        )

    @server.tool()
    async def get_query_run(run_id: str) -> dict[str, Any]:
        """Retrieve the stored details for a previous knowledge-base query."""
        return await request("GET", f"/v1/runs/{run_id}")

    return server


def main() -> None:
    base_url = os.environ.get("YOUJU_MCP_BASE_URL", "http://localhost:8000")
    api_key = os.environ.get("YOUJU_MCP_API_KEY")
    if not api_key:
        raise SystemExit("YOUJU_MCP_API_KEY must be set")
    try:
        timeout = float(os.environ.get("YOUJU_MCP_TIMEOUT_SECONDS", "30"))
    except ValueError as error:
        raise SystemExit("YOUJU_MCP_TIMEOUT_SECONDS must be a number") from error
    create_server(base_url, api_key, timeout=timeout).run(transport="stdio")


if __name__ == "__main__":
    main()
