"""Evidence-reflective RAG 的 LangGraph 工作流。

可观测性：每个节点用 ``_instrument`` 包装，``timed`` 上下文管理器记录 stage 耗时与
异常（结构化日志带 event/duration_ms/status），不改动流水线逻辑本身。
"""

import functools
import inspect
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import comparison, delta, multihop
from .observability import timed
from .schemas import (
    EvidenceDecision,
    EvidenceDecisionType,
    RetrievalResult,
    Route,
    VerificationStatus,
)


def _instrument(name, fn):
    """为 Graph 节点套一层耗时打点，兼容同步/异步节点（知识点：装饰器 + ContextVar）。"""
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(state):
            with timed(f"node.{name}"):
                return await fn(state)

        return async_wrapper

    @functools.wraps(fn)
    def sync_wrapper(state):
        with timed(f"node.{name}"):
            return fn(state)

    return sync_wrapper


class RagGraphState(TypedDict, total=False):
    """显式 RAG 节点之间传递的 Graph State。"""

    knowledge_base_id: str
    question: str
    run_id: str
    route: str | None
    answer: str | None
    round: int
    retrieval_rounds: int
    degraded_embedding: bool
    embedding_backend: str | None
    reflection_rounds: int
    queries: list[str]
    retrieval_results: list[Any]
    evidence: Any
    gate_decision: Any
    failure_report: Any
    reflection_plan: Any
    verification_report: Any
    #: 派生结论行（差值与百分比）：校验时改走「从引用片段重算」
    derived_claims: list[str]


def retrieval_top_k(question: str, settings) -> int | None:
    """比较类/两跳问题需要更深候选：要在多个片段里找同名属性的多个取值。

    普通问题仍返回 ``None``（沿用 ``retrieve_top_k``），避免无谓地放大上下文。
    """
    base = getattr(settings, "retrieve_top_k", None)
    deep = comparison.detect(question) is not None
    if not deep and getattr(settings, "enable_delta", True):
        deep = delta.is_interval(question)
    if not deep and getattr(settings, "enable_multihop", True):
        deep = multihop.detect(question) is not None
    if not deep or not getattr(settings, "enable_comparison", True):
        return base
    return max(int(base or 0), int(getattr(settings, "comparison_top_k", 12)))


def _trace(repository, run_id, stage, payload):
    repository.append_trace(run_id, stage, payload)


def build_rag_graph(components, checkpointer=None):
    """构建并编译由显式 RAG 节点组成的 Graph。"""
    repository = components.repository
    settings = components.settings
    max_retrieval_rounds = getattr(settings, "max_retrieval_rounds", 2)
    max_reflection_rounds = getattr(settings, "max_reflection_rounds", 1)

    def initialize(state):
        run = repository.create_run(state["knowledge_base_id"], state["question"])
        _trace(repository, run.id, "query_received", dict(state))
        return {
            "run_id": run.id,
            "round": 0,
            "retrieval_rounds": 0,
            "reflection_rounds": 0,
            "queries": [state["question"]],
            "retrieval_results": [],
        }

    async def retrieve(state):
        round_number = state["round"] + 1
        queries = state.get("queries") or [state["question"]]
        # 比较类问题要更多候选；这个深度必须同时作用于检索与融合，
        # 否则融合时又按 retrieve_top_k 截断，放大候选就白做了（实测只剩 1 条）。
        # 普通问题不传 top_k：保持既有调用契约，第三方/stub 检索器不需要跟着改签名。
        default_top_k = getattr(settings, "retrieve_top_k", None)
        effective_top_k = retrieval_top_k(state["question"], settings)
        if effective_top_k == default_top_k:
            results = await components.retriever.retrieve_many(state["knowledge_base_id"], queries)
        else:
            results = await components.retriever.retrieve_many(
                state["knowledge_base_id"], queries, top_k=effective_top_k
            )
        all_results = [*state.get("retrieval_results", []), *results]
        result = components.retriever.fuse_round_results(all_results, top_k=effective_top_k)
        reranked = False
        if getattr(components, "reranker", None) is not None:
            result = components.reranker.rerank(state["question"], result)
            reranked = True
        _trace(
            repository,
            state["run_id"],
            "retrieval",
            {
                "round": round_number,
                "queries": queries,
                "index_version_id": result.index_version_id,
                "query": result.query,
                "hit_count": len(result.hits),
                "reranked": reranked,
                "degraded_embedding": result.degraded_embedding,
                "hits": [
                    {
                        "chunk_id": hit.chunk_id,
                        "rank": hit.rank,
                        "dense_score": hit.dense_score,
                        "bm25_score": hit.bm25_score,
                        "rerank_score": hit.rerank_score,
                    }
                    for hit in result.hits
                ],
            },
        )
        return {
            "round": round_number,
            "retrieval_rounds": round_number,
            "retrieval_results": all_results,
            "degraded_embedding": result.degraded_embedding,
            "embedding_backend": result.embedding_backend,
            "evidence": components.evidence_builder.build(result),
        }

    def evidence_gate(state):
        # 阈值必须与检索**实际使用的向量空间**一致：语义向量余弦 0.4-0.9、字符 n-gram
        # 只有 0.05-0.5，共用一个绝对值会把正确证据判成「不足」（配置与索引不一致、
        # 或远端不可用降级时都会发生）。
        resolver = getattr(components, "gate_resolver", None)
        gate = resolver(state.get("embedding_backend")) if resolver else components.gate
        decision = gate.evaluate(state["evidence"], question=state["question"])
        _trace(
            repository,
            state["run_id"],
            "evidence_gate",
            {
                "round": state["round"],
                "decision": decision.decision.value,
                "reason": decision.reason,
                "missing_facts": decision.missing_facts,
                "confidence": decision.confidence,
                "selected_chunk_ids": state["evidence"].selected_chunk_ids,
            },
        )
        return {"gate_decision": decision}

    async def reflection(state):
        report = components.failure_attributor.attribute_abstention(
            state["run_id"],
            state["retrieval_results"][-1]
            if state["retrieval_results"]
            else RetrievalResult(query=state["question"]),
            state["gate_decision"],
        )
        plan = components.reflection_planner.plan(report)
        plan = await components.reflection_executor.execute(state["question"], plan)
        count = state.get("reflection_rounds", 0) + 1
        _trace(
            repository,
            state["run_id"],
            "reflection",
            {
                "round": state["round"],
                "reflection_round": count,
                "strategy": plan.strategy.value,
                "reason": plan.reason,
                "rewritten_queries": plan.rewritten_queries,
            },
        )
        return {
            "failure_report": report,
            "reflection_plan": plan,
            "reflection_rounds": count,
            "queries": plan.rewritten_queries,
        }

    async def generation(state):
        # 两跳（「毛利率最高的季度，营业收入是多少」）：先比较定实体，再取该实体的另一属性。
        # 只有两跳都拿到原文整句才算成功；缺任何一半都拒答——只答前半句等于没回答问题。
        hits = state["evidence"].hits
        answer = None
        short_circuit_reason = None
        derived_claims: list[str] = []

        # 区间比较（「第三季度比第二季度增长多少」）：这是算术，不是检索。
        # 两条原句各自带引用，差值/百分比作为**派生结论**单独一行——
        # 它不在任何原文里，因此校验改走「从引用片段重算」（见 DeltaClaimVerifier）。
        if getattr(settings, "enable_delta", True):
            delta_resolved = delta.resolve(state["question"], hits)
            if delta_resolved is not None:
                delta_kind, outcome = delta_resolved
                _trace(
                    repository,
                    state["run_id"],
                    "delta",
                    {
                        "round": state["round"],
                        "kind": delta_kind,
                        "answer": outcome.answer,
                        "derived": outcome.derived_lines(),
                        "failure": outcome.reason or None,
                    },
                )
                if outcome.answer:
                    answer = outcome.answer
                    derived_claims = outcome.derived_lines()
                else:
                    answer = "证据不足。"
                    short_circuit_reason = outcome.reason or "the delta cannot be computed"

        if answer is None and getattr(settings, "enable_multihop", True):
            plan = multihop.detect(state["question"])
            if plan is not None:
                hop_result = multihop.resolve(plan, hits)
                _trace(
                    repository,
                    state["run_id"],
                    "multihop",
                    {
                        "round": state["round"],
                        "hop1_scope": plan.comparison_scope,
                        "hop2_followup": plan.followup,
                        "hop1_winner": (
                            f"{hop_result.winner.label} {hop_result.winner.display}"
                            if hop_result is not None
                            else None
                        ),
                        "answer": hop_result.answer if hop_result else None,
                        "missing_attributes": list(hop_result.missing) if hop_result else [],
                        "failure": hop_result.reason
                        if hop_result and not hop_result.answer
                        else None,
                        "basis": (
                            multihop.describe(hop_result)
                            if hop_result is not None
                            else "hop1 found fewer than two comparable values"
                        ),
                    },
                )
                if hop_result is not None and hop_result.answer:
                    answer = hop_result.answer
                else:
                    answer = "证据不足。"
                    short_circuit_reason = (
                        hop_result.reason
                        if hop_result is not None and hop_result.reason
                        else "the evidence does not support the first hop of a multi-hop question"
                    )

        # 一句里同时挑多个极值（「毛利率最高、净利润最低的那个季度」）：没有唯一答案。
        # 这类问题以前会落到生成器手里，挑一条最相关的句子冒充结论——宁可拒答。
        if answer is None:
            ambiguity = multihop.ambiguous(state["question"])
            if ambiguity is not None:
                _trace(
                    repository,
                    state["run_id"],
                    "multihop",
                    {"round": state["round"], "skipped": ambiguity},
                )
                answer = "证据不足。"
                short_circuit_reason = ambiguity

        # 跨片段比较（「哪个季度毛利率最高」）：抽取式生成器只会挑最相关的一句，
        # 不会比较数值。这里先用确定性比较器试一次，成功就用它的原句 + 引用。
        comparison_result = None
        if answer is None and getattr(settings, "enable_comparison", True):
            comparison_result = comparison.compare(state["question"], hits)
        if answer is None and comparison_result is not None:
            _trace(
                repository,
                state["run_id"],
                "comparison",
                {
                    "round": state["round"],
                    "answer": comparison_result.answer,
                    "basis": comparison.describe(comparison_result),
                },
            )
            answer = comparison_result.answer
        elif (
            answer is None
            and getattr(settings, "enable_comparison", True)
            and comparison.detect(state["question"])
        ):
            # 问题明确在要求比较，但证据里凑不齐两个可比取值：直接拒答。
            # 不能退回「挑最相关的一句」——那会把某一个季度的数字说成「最高」。
            _trace(
                repository,
                state["run_id"],
                "comparison",
                {"round": state["round"], "skipped": "fewer than two comparable values"},
            )
            answer = "证据不足。"
        elif answer is None:
            answer = await components.generator.generate(state["question"], state["evidence"])
        # 生成器找不到能回答问题的整句时会输出「证据不足。」。这属于拒答，
        # 不能当成 success 返回（早期版本会把它当作正常答案通过校验）。
        abstained = not answer or answer.strip().rstrip("。.") == "证据不足"
        _trace(
            repository,
            state["run_id"],
            "answer_generation",
            {
                "round": state["round"],
                "answer": answer,
                "abstained": abstained,
                "evidence_chunk_ids": state["evidence"].selected_chunk_ids,
            },
        )
        if abstained:
            # 两跳失败要说清是哪一跳、缺什么，否则失败报告只有一句
            # 「没有句子能回答问题」，排查时得把 trace 逐条翻回来。
            decision = EvidenceDecision(
                decision=EvidenceDecisionType.RETRY,
                reason=short_circuit_reason or "no retrieved sentence answers the question",
                missing_facts=(
                    [short_circuit_reason]
                    if short_circuit_reason
                    else ["the evidence does not contain a sentence that answers the question"]
                ),
                confidence=state["gate_decision"].confidence if state.get("gate_decision") else 0.0,
            )
            return {"answer": None, "gate_decision": decision}
        return {"answer": answer, "derived_claims": derived_claims}

    def generation_route(state):
        return "verification" if state.get("answer") else "finalize"

    def verification(state):
        derived = state.get("derived_claims") or []
        report = (
            components.verifier.verify(state["answer"], state["evidence"], derived=derived)
            if derived
            else components.verifier.verify(state["answer"], state["evidence"])
        )
        _trace(
            repository,
            state["run_id"],
            "answer_verification",
            {
                "round": state["round"],
                "status": report.status.value,
                "claim_count": len(report.claims),
                "issues": [issue.model_dump(mode="json") for issue in report.issues],
                "verified_citation_ids": report.verified_citation_ids,
            },
        )
        return {"verification_report": report}

    def finalize(state):
        report = state.get("verification_report")
        if report and report.status is VerificationStatus.PASS:
            route = Route.SUCCESS
            repository.complete_run(state["run_id"], route, state.get("answer"))
        elif report:
            failure = components.failure_attributor.attribute_verifier_failure(
                state["run_id"], report
            )
            repository.save_failure_and_complete_run(
                state["run_id"], failure, Route.VERIFICATION_FAILED
            )
            route = Route.VERIFICATION_FAILED
        elif state.get("gate_decision"):
            failure = components.failure_attributor.attribute_abstention(
                state["run_id"],
                state["retrieval_results"][-1]
                if state["retrieval_results"]
                else RetrievalResult(query=state["question"]),
                state["gate_decision"],
            )
            route = (
                Route.CLARIFY
                if state["gate_decision"].decision is EvidenceDecisionType.CLARIFY
                else Route.ABSTAIN
            )
            repository.save_failure_and_complete_run(state["run_id"], failure, route)
        else:
            route = Route.ABSTAIN
            repository.complete_run(state["run_id"], route)
        return {"route": route.value}

    def gate_route(state):
        if state["gate_decision"].decision is EvidenceDecisionType.ANSWER:
            return "generation"
        if not state["evidence"].index_version_id:
            return "finalize"
        if (
            getattr(settings, "enable_reflection", True)
            and state["round"] < max_retrieval_rounds
            and state.get("reflection_rounds", 0) < max_reflection_rounds
        ):
            return "reflection"
        return "finalize"

    def verification_route(state):
        return "finalize"

    def reflection_route(state):
        plan = state.get("reflection_plan")
        return "retrieve" if plan and plan.rewritten_queries else "finalize"

    graph = StateGraph(RagGraphState)
    graph.add_node("initialize", _instrument("initialize", initialize))
    graph.add_node("retrieve", _instrument("retrieve", retrieve))
    graph.add_node("evidence_gate", _instrument("evidence_gate", evidence_gate))
    graph.add_node("reflection", _instrument("reflection", reflection))
    graph.add_node("generation", _instrument("generation", generation))
    graph.add_node("verification", _instrument("verification", verification))
    graph.add_node("finalize", _instrument("finalize", finalize))
    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", "retrieve")
    graph.add_edge("retrieve", "evidence_gate")
    graph.add_conditional_edges("evidence_gate", gate_route)
    graph.add_conditional_edges("reflection", reflection_route)
    graph.add_conditional_edges("generation", generation_route)
    graph.add_conditional_edges("verification", verification_route)
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


class RagGraphService:
    """已编译的 RAG Graph 外观层，对外保持原 query() 服务契约。"""

    def __init__(self, components, checkpointer=None):
        self.graph = build_rag_graph(components, checkpointer=checkpointer)
        self.repository = components.repository

    async def query(self, knowledge_base_id: str, question: str):
        """执行已编译的 Graph，并返回持久化的 Run 实体。"""
        state = await self.graph.ainvoke(
            {
                "knowledge_base_id": knowledge_base_id,
                "question": question,
            }
        )
        return self.repository.get_run(state["run_id"])
