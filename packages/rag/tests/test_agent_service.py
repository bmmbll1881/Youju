import asyncio

from evidence_reflective_rag.components import RagComponents
from evidence_reflective_rag.graph import RagGraphService
from evidence_reflective_rag.schemas import Route

CONTENT = "2025 年第三季度营收为 100 万元。"


class _SpyGenerator:
    """记录接收到的问题与证据集，返回预设答案（用于契约断言与失败路径）"""

    def __init__(self, answer):
        self.answer = answer
        self.questions = []
        self.evidence = None

    async def generate(self, question, evidence):
        self.questions.append(question)
        self.evidence = evidence
        return self.answer


class _SpyVerifier:
    """记录 Verifier 接收到的证据集，内部委托真实 VerificationService"""

    def __init__(self, inner):
        self.inner = inner
        self.evidence = None

    def verify(self, answer, evidence):
        self.evidence = evidence
        return self.inner.verify(answer, evidence)


def _agent(container, generator, verifier=None):
    components = RagComponents(
        repository=container.repository,
        retriever=container.retriever,
        evidence_builder=container.evidence_builder,
        gate=container.evidence_gate,
        generator=generator,
        verifier=verifier or container.verifier,
        failure_attributor=container.failure_attributor,
        reflection_planner=container.reflection_planner,
        reflection_executor=container.reflection_executor,
        settings=container.settings,
    )
    return RagGraphService(components)


def _prepare_indexed_kb(container, name="E2E"):
    kb = container.repository.create_knowledge_base(name)
    container.ingestion.accept_upload(kb.id, "report.txt", CONTENT.encode("utf-8"))
    asyncio.run(container.ingestion.build_index(kb.id))
    return kb


def test_query_end_to_end_returns_cited_answer(client, container):
    kb = _prepare_indexed_kb(container)
    # query 与 chunk.text 完全一致：确定性 embedding 同文本同向量，相似度恒为 1.0，避免随机性
    response = client.post("/v1/query", json={"knowledge_base_id": kb.id, "question": CONTENT})
    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "success"
    assert "[S1]" in body["answer"]

    detail = client.get(f"/v1/runs/{body['run_id']}")
    assert detail.status_code == 200
    traces = detail.json()["traces"]
    assert [trace["stage"] for trace in traces] == [
        "query_received",
        "retrieval",
        "evidence_gate",
        "answer_generation",
        "answer_verification",
    ]
    payloads = {trace["stage"]: trace["payload"] for trace in traces}
    assert payloads["retrieval"]["hit_count"] == 1
    assert payloads["evidence_gate"]["decision"] == "answer"
    assert payloads["answer_verification"]["status"] == "pass"
    assert payloads["answer_verification"]["issues"] == []


def test_query_without_active_index_abstains(client, container):
    kb = container.repository.create_knowledge_base("NoIndex")
    response = client.post("/v1/query", json={"knowledge_base_id": kb.id, "question": "anything"})
    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "abstain"
    assert body["answer"] is None

    detail = client.get(f"/v1/runs/{body['run_id']}").json()
    gate = next(trace for trace in detail["traces"] if trace["stage"] == "evidence_gate")
    assert gate["payload"]["decision"] == "retry"
    assert gate["payload"]["reason"]
    assert [trace["stage"] for trace in detail["traces"]] == [
        "query_received",
        "retrieval",
        "evidence_gate",
        "failure_attribution",
    ]
    report_response = client.get(f"/v1/runs/{body['run_id']}/failure-report")
    assert report_response.status_code == 200
    assert report_response.json()["failure_type"] == "evidence_absent"


def test_query_rejects_unknown_knowledge_base(client):
    response = client.post("/v1/query", json={"knowledge_base_id": "kb_x", "question": "q"})
    assert response.status_code == 404


def test_gate_generation_and_verifier_share_same_evidence_set(container):
    kb = _prepare_indexed_kb(container, "Contract")
    spy_generator = _SpyGenerator(f"{CONTENT} [S1]")
    spy_verifier = _SpyVerifier(container.verifier)
    agent = _agent(container, spy_generator, spy_verifier)
    run = asyncio.run(agent.query(kb.id, CONTENT))
    assert run.route is Route.SUCCESS
    assert spy_generator.questions == [CONTENT]

    payloads = {trace.stage: trace.payload for trace in container.repository.list_traces(run.id)}
    # 契约：Gate 审核的 EvidenceSet == Generation 使用的 EvidenceSet == Verifier 检查的 EvidenceSet
    assert spy_generator.evidence is not None
    assert spy_verifier.evidence is spy_generator.evidence
    assert (
        payloads["evidence_gate"]["selected_chunk_ids"] == spy_generator.evidence.selected_chunk_ids
    )
    assert (
        payloads["answer_generation"]["evidence_chunk_ids"]
        == spy_generator.evidence.selected_chunk_ids
    )
    assert payloads["answer_verification"]["status"] == "pass"


def test_uncited_answer_routes_to_verification_failed(container):
    kb = _prepare_indexed_kb(container, "Uncited")
    agent = _agent(container, _SpyGenerator("公司经营表现良好。"))
    run = asyncio.run(agent.query(kb.id, CONTENT))
    assert run.route is Route.VERIFICATION_FAILED
    payloads = {trace.stage: trace.payload for trace in container.repository.list_traces(run.id)}
    issues = payloads["answer_verification"]["issues"]
    assert payloads["answer_verification"]["status"] == "fail"
    assert any(issue["issue_type"] == "unsupported_claim" for issue in issues)
    assert any("公司经营表现良好" in issue["claim_text"] for issue in issues)


def test_invalid_citation_routes_to_verification_failed(container):
    kb = _prepare_indexed_kb(container, "InvalidCitation")
    agent = _agent(container, _SpyGenerator(f"{CONTENT} [S9]"))
    run = asyncio.run(agent.query(kb.id, CONTENT))
    assert run.route is Route.VERIFICATION_FAILED
    payloads = {trace.stage: trace.payload for trace in container.repository.list_traces(run.id)}
    issues = payloads["answer_verification"]["issues"]
    assert any(
        issue["issue_type"] == "invalid_citation" and issue["citation_ids"] == ["S9"]
        for issue in issues
    )
    report = container.repository.get_failure_report(run.id)
    assert report.failure_type.value == "citation_mismatch"
    assert report.verifier_issue_ids
    attribution = next(
        trace
        for trace in container.repository.list_traces(run.id)
        if trace.stage == "failure_attribution"
    )
    assert attribution.payload["failure_report_id"] == report.id


def test_run_detail_returns_404_for_unknown_run(client):
    assert client.get("/v1/runs/run_missing").status_code == 404


def test_generator_abstain_routes_to_abstain_not_success(container):
    """生成器输出"证据不足。"属于拒答，不能当成 success 通过校验。

    早期版本会把它当作普通答案送进 Verifier（abstain 句免校验 → PASS），
    结果路由是 success 但答案其实是拒答，前端会误以为答出来了。
    """
    kb = _prepare_indexed_kb(container, "GeneratorAbstain")
    agent = _agent(container, _SpyGenerator("证据不足。"))

    run = asyncio.run(agent.query(kb.id, "2025 年第三季度营收是多少？"))

    assert run.route is Route.ABSTAIN
    assert run.answer is None
