"""流水线：图编排、反思重试、失败归因。

覆盖三条主路径：一次过（gate → 生成 → 校验 → success）、
证据不足（gate 拒 → 反思重写 → 仍不足 → abstain）、校验失败（verification_failed）。
失败归因同时检查"类型"与"具体原因"。
"""

import asyncio
from datetime import UTC, datetime

import pytest

from evidence_reflective_rag.components import RagComponents
from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.evidence import EvidenceGate, EvidenceSetBuilder
from evidence_reflective_rag.failure_attribution import FailureAttributor
from evidence_reflective_rag.graph import RagGraphService
from evidence_reflective_rag.schemas import (
    EvidenceDecision,
    EvidenceDecisionType,
    FailureType,
    RetrievalHit,
    RetrievalResult,
    Route,
    SourceLocation,
    VerificationIssue,
    VerificationIssueType,
    VerificationReport,
    VerificationStatus,
)

GRAPH_CONTENT = "2025 年第三季度营收为 100 万元。"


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


def graph_agent(container, generator, verifier=None):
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
    container.ingestion.accept_upload(kb.id, "report.txt", GRAPH_CONTENT.encode("utf-8"))
    asyncio.run(container.ingestion.build_index(kb.id))
    return kb


def test_query_end_to_end_returns_cited_answer(container):
    """端到端：问题 → 检索 → 门控 → 生成 → 校验，产出可引用答案与完整轨迹。"""
    kb = _prepare_indexed_kb(container)
    # query 与 chunk.text 完全一致：确定性 embedding 同文本同向量，相似度恒为 1.0
    run = asyncio.run(container.agent.query(kb.id, GRAPH_CONTENT))

    assert run.route is Route.SUCCESS
    assert "[S1]" in (run.answer or "")

    traces = container.repository.list_traces(run.id)
    assert [trace.stage for trace in traces] == [
        "query_received",
        "retrieval",
        "evidence_gate",
        "answer_generation",
        "answer_verification",
    ]
    payloads = {trace.stage: trace.payload for trace in traces}
    assert payloads["retrieval"]["hit_count"] == 1
    assert payloads["evidence_gate"]["decision"] == "answer"
    assert payloads["answer_verification"]["status"] == "pass"
    assert payloads["answer_verification"]["issues"] == []


def test_query_without_active_index_abstains(container):
    """没有可用索引时必须拒答，并留下可解释的失败归因。"""
    kb = container.repository.create_knowledge_base("NoIndex")

    run = asyncio.run(container.agent.query(kb.id, "anything"))

    assert run.route is Route.ABSTAIN
    assert run.answer is None
    traces = container.repository.list_traces(run.id)
    gate = next(trace for trace in traces if trace.stage == "evidence_gate")
    assert gate.payload["decision"] == "retry"
    assert gate.payload["reason"]
    assert [trace.stage for trace in traces] == [
        "query_received",
        "retrieval",
        "evidence_gate",
        "failure_attribution",
    ]
    report = container.repository.get_failure_report(run.id)
    assert report is not None and report.failure_type is FailureType.EVIDENCE_ABSENT


def test_gate_generation_and_verifier_share_same_evidence_set(container):
    kb = _prepare_indexed_kb(container, "Contract")
    spy_generator = _SpyGenerator(f"{GRAPH_CONTENT} [S1]")
    spy_verifier = _SpyVerifier(container.verifier)
    agent = graph_agent(container, spy_generator, spy_verifier)
    run = asyncio.run(agent.query(kb.id, GRAPH_CONTENT))
    assert run.route is Route.SUCCESS
    assert spy_generator.questions == [GRAPH_CONTENT]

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
    agent = graph_agent(container, _SpyGenerator("公司经营表现良好。"))
    run = asyncio.run(agent.query(kb.id, GRAPH_CONTENT))
    assert run.route is Route.VERIFICATION_FAILED
    payloads = {trace.stage: trace.payload for trace in container.repository.list_traces(run.id)}
    issues = payloads["answer_verification"]["issues"]
    assert payloads["answer_verification"]["status"] == "fail"
    assert any(issue["issue_type"] == "unsupported_claim" for issue in issues)
    assert any("公司经营表现良好" in issue["claim_text"] for issue in issues)


def test_invalid_citation_routes_to_verification_failed(container):
    kb = _prepare_indexed_kb(container, "InvalidCitation")
    agent = graph_agent(container, _SpyGenerator(f"{GRAPH_CONTENT} [S9]"))
    run = asyncio.run(agent.query(kb.id, GRAPH_CONTENT))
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


def test_generator_abstain_routes_to_abstain_not_success(container):
    """生成器输出"证据不足。"属于拒答，不能当成 success 通过校验。

    早期版本会把它当作普通答案送进 Verifier（abstain 句免校验 → PASS），
    结果路由是 success 但答案其实是拒答，前端会误以为答出来了。
    """
    kb = _prepare_indexed_kb(container, "GeneratorAbstain")
    agent = graph_agent(container, _SpyGenerator("证据不足。"))

    run = asyncio.run(agent.query(kb.id, "2025 年第三季度营收是多少？"))

    assert run.route is Route.ABSTAIN
    assert run.answer is None


def reflection_result(chunk_id, score, query):
    hit = RetrievalHit(
        chunk_id=chunk_id,
        text=f"fact {chunk_id}",
        contextual_text=f"fact {chunk_id}",
        source=SourceLocation(document_id="doc_1"),
        dense_score=score,
        rank=1,
    )
    return RetrievalResult(index_version_id="idx_1", hits=[hit], query=query)


class _RoundRetriever:
    def __init__(self):
        self.calls = []

    async def retrieve_many(self, knowledge_base_id, queries):
        self.calls.append(list(queries))
        if len(self.calls) == 1:
            return [RetrievalResult(index_version_id="idx_1", query=queries[0])]
        return [
            reflection_result("chunk_1", 0.9, queries[0]),
            reflection_result("chunk_2", 0.8, queries[0]),
        ]

    def fuse_round_results(self, results, top_k=None):
        hits = {}
        for result in results:
            for hit in result.hits:
                hits[hit.chunk_id] = max(
                    hits.get(hit.chunk_id, hit),
                    hit,
                    key=lambda item: item.dense_score,
                )
        ordered = sorted(hits.values(), key=lambda item: -item.dense_score)[:top_k]
        return RetrievalResult(
            index_version_id="idx_1",
            hits=ordered,
            query="; ".join(r.query for r in results),
        )


class _EvidenceRetriever(_RoundRetriever):
    async def retrieve_many(self, knowledge_base_id, queries):
        self.calls.append(list(queries))
        return [reflection_result("chunk_1", 0.9, queries[0])]


class _Generator:
    def __init__(self):
        self.calls = 0

    async def generate(self, question, evidence):
        self.calls += 1
        return "fact chunk_1 [S1]"


class _Verifier:
    def __init__(self):
        self.calls = 0

    def verify(self, answer, evidence):
        self.calls += 1
        return VerificationReport(
            status=VerificationStatus.PASS,
            created_at=datetime.now(UTC),
        )


class _FailingVerifier(_Verifier):
    def verify(self, answer, evidence):
        self.calls += 1
        return VerificationReport(
            status=VerificationStatus.FAIL,
            created_at=datetime.now(UTC),
        )


class _Planner:
    def plan(self, report):
        from evidence_reflective_rag.schemas import ReflectionPlan, ReflectionStrategy

        return ReflectionPlan(
            strategy=ReflectionStrategy.EXPAND_LEXICAL_TERMS,
            reason="missing evidence",
        )


class _Executor:
    async def execute(self, question, plan):
        return plan.model_copy(update={"rewritten_queries": ["rewritten query"]})


def reflection_agent(container, retriever, generator, verifier, settings):
    components = RagComponents(
        repository=container.repository,
        retriever=retriever,
        evidence_builder=EvidenceSetBuilder(),
        gate=EvidenceGate(min_score=0.2),
        generator=generator,
        verifier=verifier,
        failure_attributor=container.failure_attributor,
        reflection_planner=_Planner(),
        reflection_executor=_Executor(),
        settings=settings,
    )
    return RagGraphService(components)


def test_two_round_flow_uses_rewritten_query_and_stops_after_success(container):
    retriever = _RoundRetriever()
    generator = _Generator()
    verifier = _Verifier()
    agent = reflection_agent(
        container,
        retriever,
        generator,
        verifier,
        Settings(data_dir=container.settings.data_dir),
    )
    kb = container.repository.create_knowledge_base("stage6")
    run = asyncio.run(agent.query(kb.id, "original query"))

    assert run.route is Route.SUCCESS
    assert retriever.calls == [["original query"], ["rewritten query"]]
    assert generator.calls == 1
    assert verifier.calls == 1


def test_reflection_can_be_disabled(container):
    retriever = _RoundRetriever()
    agent = reflection_agent(
        container,
        retriever,
        _Generator(),
        _Verifier(),
        Settings(
            data_dir=container.settings.data_dir,
            enable_reflection=False,
        ),
    )
    kb = container.repository.create_knowledge_base("disabled")
    run = asyncio.run(agent.query(kb.id, "original query"))

    assert run.route is Route.ABSTAIN
    assert len(retriever.calls) == 1
    assert not [
        trace for trace in container.repository.list_traces(run.id) if trace.stage == "reflection"
    ]


def test_verifier_failure_finishes_without_retry_generation(container):
    retriever = _EvidenceRetriever()
    generator = _Generator()
    verifier = _FailingVerifier()
    agent = reflection_agent(
        container,
        retriever,
        generator,
        verifier,
        Settings(data_dir=container.settings.data_dir),
    )
    kb = container.repository.create_knowledge_base("verifier-retry")
    run = asyncio.run(agent.query(kb.id, "original query"))

    assert run.route is Route.VERIFICATION_FAILED
    assert len(retriever.calls) == 1
    assert generator.calls == 1
    assert verifier.calls == 1


def test_failure_history_preserves_each_report(container):
    kb = container.repository.create_knowledge_base("history")
    run = container.repository.create_run(kb.id, "question")
    from evidence_reflective_rag.failure_attribution import FailureAttributor
    from evidence_reflective_rag.schemas import EvidenceDecision, RetrievalResult

    attributor = FailureAttributor()
    report1 = attributor.attribute_abstention(
        run.id,
        RetrievalResult(query="q1"),
        EvidenceDecision(decision=EvidenceDecisionType.RETRY, reason="empty"),
    )
    report2 = attributor.attribute_abstention(
        run.id,
        RetrievalResult(query="q2"),
        EvidenceDecision(decision=EvidenceDecisionType.RETRY, reason="empty"),
    )
    container.repository.save_failure_and_complete_run(run.id, report1, Route.ABSTAIN)
    container.repository.save_failure_and_complete_run(run.id, report2, Route.ABSTAIN)

    assert [item.id for item in container.repository.list_failure_reports(run.id)] == [
        report1.id,
        report2.id,
    ]


def failure_hit(chunk_id: str) -> RetrievalHit:
    """构造一条最小命中（失败归因只关心 id 与分数）。"""
    return RetrievalHit(
        chunk_id=chunk_id,
        text="证据原文",
        contextual_text="",
        source=SourceLocation(document_id="doc_1"),
        dense_score=0.9,
        rank=1,
    )


def failure_report(issue_types) -> VerificationReport:
    """构造一份 FAIL 的校验报告：每个 issue 都指向 chunk_1。"""
    issues = [
        VerificationIssue(issue_type=issue_type, chunk_ids=["chunk_1"], citation_ids=["S1"])
        for issue_type in issue_types
    ]
    return VerificationReport(
        status=VerificationStatus.FAIL,
        claims=[],
        issues=issues,
        verified_citation_ids=[],
        created_at=datetime.now(UTC),
    )


def test_empty_retrieval_is_classified_as_evidence_absent():
    report = FailureAttributor().attribute_abstention(
        "run_1",
        RetrievalResult(query="q"),
        EvidenceDecision(
            decision=EvidenceDecisionType.RETRY,
            reason="no hits",
        ),
    )
    assert report.failure_type is FailureType.EVIDENCE_ABSENT
    assert report.evidence_chunk_ids == []
    assert report.run_id == "run_1"
    assert report.id.startswith("failure_")


def test_clarification_takes_priority_over_missing_hits():
    report = FailureAttributor().attribute_abstention(
        "run_1",
        RetrievalResult(query="q"),
        EvidenceDecision(
            decision=EvidenceDecisionType.CLARIFY,
            reason="ambiguous",
        ),
    )
    assert report.failure_type is FailureType.AMBIGUOUS_QUESTION


@pytest.mark.parametrize(
    ("issue_type", "failure_type"),
    [
        (VerificationIssueType.INVALID_CITATION, FailureType.CITATION_MISMATCH),
        (VerificationIssueType.NUMERIC_MISMATCH, FailureType.NUMERIC_MISMATCH),
        (VerificationIssueType.TEMPORAL_MISMATCH, FailureType.TEMPORAL_MISMATCH),
        (VerificationIssueType.UNSUPPORTED_CLAIM, FailureType.UNSUPPORTED_CLAIM),
    ],
)
def test_verifier_issue_types_are_classified(issue_type, failure_type):
    report = FailureAttributor().attribute_verifier_failure(
        "run_1",
        failure_report([issue_type]),
    )
    assert report.failure_type is failure_type
    assert report.evidence_chunk_ids == ["chunk_1"]
    assert len(report.verifier_issue_ids) == 1


def test_verifier_failure_requires_failed_report():
    report = failure_report([])
    report.status = VerificationStatus.PASS
    with pytest.raises(ValueError, match="FAIL verification report"):
        FailureAttributor().attribute_verifier_failure("run_1", report)


def test_abstention_report_carries_the_concrete_reason():
    """报告要带上**这一次**的具体原因，而不是只有按类型写死的通用文案。

    门控/两跳/区间比较已经把原因算清楚了（"缺第三季度的研发费用"），
    在这里被压成固定文案，调用方就只能说"证据不足"。
    """
    report = FailureAttributor().attribute_abstention(
        "run_1",
        RetrievalResult(query="q", hits=[failure_hit("chunk_1")]),
        EvidenceDecision(
            decision=EvidenceDecisionType.RETRY,
            reason="no evidence for 研发费用 on 第三季度",
            missing_facts=["no evidence for 研发费用 on 第三季度"],
        ),
    )

    assert report.detail == "no evidence for 研发费用 on 第三季度"
    # root_cause 保持通用表述：它用于聚合统计
    assert report.root_cause != report.detail


def test_verifier_failure_report_carries_the_first_issue_reason():
    """校验失败同理：第一条问题的原文就是最具体的原因。"""
    report = FailureAttributor().attribute_verifier_failure(
        "run_2",
        VerificationReport(
            status=VerificationStatus.FAIL,
            issues=[
                VerificationIssue(
                    issue_type=VerificationIssueType.NUMERIC_MISMATCH,
                    chunk_ids=["chunk_1"],
                    reason="derived delta 12万元 does not match the cited values",
                )
            ],
            created_at=datetime.now(UTC),
        ),
    )

    assert report.failure_type is FailureType.NUMERIC_MISMATCH
    assert report.detail == "derived delta 12万元 does not match the cited values"
