"""服务层：HTTP API 与 MCP 工具契约。

关注契约稳定性：状态码映射、知识库别名解析、引用与证据的整形、
拒答路径仍可追溯（run_id / failure_type / reason）。
"""

import asyncio

import pytest

from evidence_reflective_rag import mcp_server
from evidence_reflective_rag.schemas import Route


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


MCP_CONTENT = "2025 年第三季度营收为 100 万元。"


@pytest.fixture
def mcp_kb(container):
    """构建一个带活跃索引的知识库，并把 container 注入 MCP 模块。"""
    knowledge_base = container.repository.create_knowledge_base("E2E")
    container.ingestion.accept_upload(knowledge_base.id, "report.txt", MCP_CONTENT.encode("utf-8"))
    asyncio.run(container.ingestion.build_index(knowledge_base.id))
    container.settings.kb_aliases = "report=E2E,report_id=" + knowledge_base.id
    container.settings.default_kb = "report"
    mcp_server.set_container(container)
    try:
        yield container, knowledge_base
    finally:
        mcp_server.set_container(None)


def _search(question: str, knowledge_base: str | None = None) -> dict:
    return asyncio.run(
        mcp_server.knowledge_search(question=question, knowledge_base=knowledge_base)
    )


# ---------------------------------------------------------------- 解析与映射


def test_status_mapping_covers_every_route():
    assert set(mcp_server._STATUS_BY_ROUTE) == set(Route)
    assert mcp_server._STATUS_BY_ROUTE[Route.SUCCESS] == "success"
    assert mcp_server._STATUS_BY_ROUTE[Route.CLARIFY] == "clarify"
    assert mcp_server._STATUS_BY_ROUTE[Route.ABSTAIN] == "abstain"
    assert mcp_server._STATUS_BY_ROUTE[Route.VERIFICATION_FAILED] == "verification_failed"


def test_parse_aliases_accepts_pairs_and_ignores_blanks():
    from evidence_reflective_rag.config import Settings

    settings = Settings(kb_aliases=" a = 财务报告 , ,b=合同条款")
    assert mcp_server._parse_aliases(settings) == {"a": "财务报告", "b": "合同条款"}


def test_parse_aliases_rejects_malformed_entry():
    from evidence_reflective_rag.config import Settings

    with pytest.raises(ValueError, match="invalid RAG_KB_ALIASES entry"):
        mcp_server._parse_aliases(Settings(kb_aliases="no-separator"))


def test_answer_citations_are_sorted_and_deduplicated():
    answer = "营收 100 万 [S2]\n净利润 20 万 [S1]\n重复 [S2]"
    assert mcp_server._answer_citations(answer) == ["S1", "S2"]
    assert mcp_server._answer_citations(None) == []


# ---------------------------------------------------------------- 成功路径


def test_knowledge_search_success_by_alias(mcp_kb):
    _, knowledge_base = mcp_kb

    result = _search("2025 年第三季度营收是多少？", "report")

    assert result["status"] == "success"
    assert result["route"] == "success"
    assert result["knowledge_base"] == "report"
    assert result["knowledge_base_id"] == knowledge_base.id
    assert result["answer"] and "[S1]" in result["answer"]
    assert result["citations"] == ["S1"]
    assert result["failure_type"] is None
    assert result["message"] is None
    assert result["run_id"].startswith("run_")

    evidence = result["evidence"]
    assert evidence and evidence[0]["citation_id"] == "S1"
    assert evidence[0]["chunk_id"]
    assert evidence[0]["preview"] == "2025 年第三季度营收为 100 万元。"
    assert evidence[0]["score"] is not None


def test_knowledge_search_accepts_kb_id_and_name(mcp_kb):
    _, knowledge_base = mcp_kb

    by_id = _search("2025 年第三季度营收是多少？", knowledge_base.id)
    by_name = _search("2025 年第三季度营收是多少？", "E2E")

    assert by_id["status"] == by_name["status"] == "success"
    assert by_id["knowledge_base_id"] == by_name["knowledge_base_id"] == knowledge_base.id


def test_knowledge_search_falls_back_to_default_kb(mcp_kb):
    result = _search("2025 年第三季度营收是多少？")

    assert result["status"] == "success"
    assert result["knowledge_base"] == "report"


def test_citations_come_from_answer_and_trace(mcp_kb):
    """引用必须同时出现在 answer 与 answer_verification trace 中。"""
    container, _ = mcp_kb
    result = _search("2025 年第三季度营收是多少？")

    traces = container.repository.list_traces(result["run_id"])
    verified = next(
        trace.payload["verified_citation_ids"]
        for trace in traces
        if trace.stage == "answer_verification"
    )
    assert result["citations"] == verified


# ---------------------------------------------------------------- 拒答路径


def test_knowledge_search_abstains_without_evidence(mcp_kb):
    """时间约束缺失时 Gate 拒绝，最终 route=abstain。"""
    result = _search("2024 年第一季度研发投入是多少？", "report")

    assert result["status"] == "abstain"
    assert result["route"] == "abstain"
    assert result["answer"] is None
    assert result["citations"] == []
    assert result["evidence"] == []
    assert result["failure_type"] == "insufficient_coverage"
    assert result["message"] == "当前知识库没有足够证据支持该问题"
    assert result["run_id"]
    # 具体原因必须透出：调用方要能说清"缺的是 2024 年的证据"，
    # 而不是只能复述一句"证据不足"
    assert result["reason"]
    assert "2024" in result["reason"] or "2024" in result["reason"].lower()
    # 具体原因必须透出：调用方要能说清"缺的是 2024 年的证据"，
    # 而不是只能复述一句"证据不足"
    assert result["reason"]
    assert "2024" in result["reason"] or "2024" in result["reason"].lower()


def test_abstain_run_detail_is_still_reachable(mcp_kb):
    result = _search("2024 年第一季度研发投入是多少？", "report")

    detail = asyncio.run(mcp_server.rag_run_detail(run_id=result["run_id"]))

    assert detail["run"]["route"] == "abstain"
    assert detail["failure_report"]["failure_type"] == "insufficient_coverage"
    assert next(trace["stage"] for trace in detail["traces"]) == "query_received"


# ---------------------------------------------------------------- 配置错误


def test_knowledge_search_requires_active_index(container):
    mcp_server.set_container(container)
    try:
        knowledge_base = container.repository.create_knowledge_base("Empty")

        result = _search("2025 年营收多少？", "Empty")

        assert result["status"] == "error"
        assert result["knowledge_base_id"] == knowledge_base.id
        assert result["run_id"] is None
        assert result["message"] == "knowledge base has no active index: Empty"
    finally:
        mcp_server.set_container(None)


def test_unknown_knowledge_base_raises_with_available_list(mcp_kb):
    with pytest.raises(ValueError, match="knowledge base not found: nope"):
        _search("2025 年营收多少？", "nope")

    with pytest.raises(ValueError, match="available: E2E"):
        _search("2025 年营收多少？", "nope")


def test_empty_question_is_rejected(mcp_kb):
    with pytest.raises(ValueError, match="question must not be empty"):
        _search("   ", "report")


# ---------------------------------------------------------------- 健康检查


def test_rag_health_reports_alias_and_readiness(mcp_kb):
    result = asyncio.run(mcp_server.rag_health())

    assert result["status"] == "ok"
    assert result["default_knowledge_base"] == "report"
    entry = result["knowledge_bases"][0]
    assert entry["name"] == "E2E"
    assert entry["ready"] is True
    assert entry["chunk_count"] >= 1
    assert entry["aliases"] == ["report", "report_id"]
