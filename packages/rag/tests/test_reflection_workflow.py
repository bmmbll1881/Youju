import asyncio
from datetime import UTC, datetime

from evidence_reflective_rag.components import RagComponents
from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.evidence import EvidenceGate, EvidenceSetBuilder
from evidence_reflective_rag.graph import RagGraphService
from evidence_reflective_rag.reflection import LLMReflectionExecutor
from evidence_reflective_rag.schemas import (
    EvidenceDecisionType,
    RetrievalHit,
    RetrievalResult,
    Route,
    SourceLocation,
    VerificationReport,
    VerificationStatus,
)


def _result(chunk_id, score, query):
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
            _result("chunk_1", 0.9, queries[0]),
            _result("chunk_2", 0.8, queries[0]),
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
        return [_result("chunk_1", 0.9, queries[0])]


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


def _agent(container, retriever, generator, verifier, settings):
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
    agent = _agent(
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
    agent = _agent(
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
    agent = _agent(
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


def test_llm_reflection_executor_parses_structured_queries():
    from evidence_reflective_rag.schemas import ReflectionPlan, ReflectionStrategy

    class _Response:
        content = '{"rewritten_queries": [" q1 ", "q2"], "reason": "expanded"}'

    class _Model:
        async def ainvoke(self, prompt):
            return _Response()

    plan = ReflectionPlan(
        strategy=ReflectionStrategy.EXPAND_LEXICAL_TERMS,
        reason="missing terms",
    )
    result = asyncio.run(
        LLMReflectionExecutor(_Model(), max_queries_per_reflection=2).execute("question", plan)
    )

    assert result.rewritten_queries == ["q1", "q2"]
    assert result.reason == "expanded"


def test_llm_reflection_executor_degrades_on_invalid_response():
    from evidence_reflective_rag.schemas import ReflectionPlan, ReflectionStrategy

    class _Model:
        async def ainvoke(self, prompt):
            raise RuntimeError("provider unavailable")

    plan = ReflectionPlan(
        strategy=ReflectionStrategy.EXPAND_LEXICAL_TERMS,
        reason="missing terms",
    )
    result = asyncio.run(LLMReflectionExecutor(_Model()).execute("question", plan))

    assert result.strategy is ReflectionStrategy.ABSTAIN
    assert result.rewritten_queries == []
