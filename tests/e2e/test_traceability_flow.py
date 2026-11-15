"""E2E：阶段 3 的 8 个可溯源验收用例，走完整管线（真实 PG/Redis + fake 模型）。"""

from __future__ import annotations

import pytest

from tests.conftest import SAMPLE_DOCUMENT
from tests.support import (
    FakeEmbedding,
    ScriptedChat,
    make_dependencies,
    make_settings,
)
from youju.domain.pipeline import IngestionPipeline, QAPipeline
from youju.domain.traceability import verify_claims
from youju.ports import Claim, Evidence, SourceRef

pytestmark = pytest.mark.e2e

DELTA_SPEC = {
    "kind": "delta",
    "left_citation": "S1",
    "right_citation": "S1",
    "left_value": "100",
    "right_value": "90",
}


async def run_flow(
    store,
    cache,
    tenant,
    kb_id: str,
    question: str,
    *,
    chat: ScriptedChat | None = None,
    break_embedding: bool = False,
    **settings_overrides,
):
    """导入一份完整语料（单 chunk，便于派生重算），再跑问答链路。"""
    settings = make_settings(
        child_target_chars=160, parent_target_chars=300, chunk_overlap_chars=0, **settings_overrides
    )
    deps = make_dependencies(settings, store=store, cache=cache, chat=chat)
    try:
        await IngestionPipeline(deps).ingest(
            tenant.context, kb_id, "report.md", SAMPLE_DOCUMENT.encode("utf-8")
        )
        if break_embedding:
            deps.models.embedding = FakeEmbedding(16, fail=True)
        return await QAPipeline(deps).answer(tenant.context, question, kb_id, trace_id="e2e-trace")
    finally:
        await deps.models.aclose()


async def test_value_question_has_citation_and_replayable_run(store, cache, tenant, kb_id):
    result = await run_flow(store, cache, tenant, kb_id, "2025 年第三季度营业收入是多少？")
    assert result.status == "success"
    assert result.answer and "[S1]" in result.answer
    assert "100" in result.answer
    assert result.citations == ("S1",)
    assert result.evidence[0].source.document_id

    run = await store.get_run(tenant.context, result.run_id)
    assert run is not None
    assert str(run["trace_id"]) == "e2e-trace"
    assert str(run["answer"]) == result.answer


async def test_wrong_attribute_binding_falls_back_to_verbatim_evidence(store, cache, tenant, kb_id):
    def handler(_question: str, _evidence: str):
        return {
            "claims": [
                {
                    "text": "2025年第三季度毛利率为100万元。",
                    "citations": ["S1"],
                    "derived": False,
                }
            ]
        }

    result = await run_flow(
        store,
        cache,
        tenant,
        kb_id,
        "2025 年第三季度毛利率是多少？",
        chat=ScriptedChat(handler),
    )
    assert result.status == "success"
    assert "毛利率为100万元" not in result.answer
    assert "[S1]" in result.answer
    # 降级必须如实标注：否则报告会把「抄原文」算成 grounded，污染 grounded-only 统计。
    assert result.usage["generation"] == "extractive"
    assert str(result.usage["degraded_reason"]).startswith("verification_failed")
    sentence = result.answer.split(" [S1]")[0]
    evidence = Evidence("S1", "c", SAMPLE_DOCUMENT, SourceRef("d", "report.md"), 0.9)
    report = verify_claims(
        [Claim(sentence, ("S1",))],
        [evidence],
        coverage_threshold=0.5,
        derived_tolerance=0.02,
    )
    assert report.ok, report.failures


async def _run_derived_claim(store, cache, tenant, kb_id, text: str):
    """用同一条派生断言跑完整问答；各处只差模型编出来的那句数值。"""

    def handler(_question: str, _evidence: str):
        return {
            "claims": [
                {
                    "text": text,
                    "citations": ["S1"],
                    "derived": True,
                    "derived_spec": DELTA_SPEC,
                }
            ]
        }

    return await run_flow(
        store,
        cache,
        tenant,
        kb_id,
        "第三季度营业收入比第二季度增长多少？",
        chat=ScriptedChat(handler),
    )


async def test_derived_delta_is_recomputed_from_citations(store, cache, tenant, kb_id):
    result = await _run_derived_claim(
        store, cache, tenant, kb_id, "第三季度营业收入较第二季度增长 10 万元。"
    )
    assert result.status == "success"
    assert "10 万元" in result.answer
    assert "[S1]" in result.answer


async def test_fake_derived_number_is_rejected(store, cache, tenant, kb_id):
    result = await _run_derived_claim(
        store, cache, tenant, kb_id, "第三季度营业收入较第二季度增长 999 万元。"
    )
    # 造假断言未通过四阶段校验，降级抽取式后答案仍必须来自原文
    assert "999" not in (result.answer or "")
    if result.status == "success":
        assert "[S1]" in result.answer


async def test_out_of_scope_question_abstains_with_reason(store, cache, tenant, kb_id):
    result = await run_flow(store, cache, tenant, kb_id, "请解释量子纠缠实验装置的关键细节。")
    assert result.status == "abstain"
    assert result.answer is None
    assert result.reason
    assert result.failure_type == "no_value"


async def test_low_score_gate_abstains(store, cache, tenant, kb_id):
    result = await run_flow(
        store,
        cache,
        tenant,
        kb_id,
        "2025 年第三季度营业收入是多少？",
        evidence_min_score=2.0,
    )
    assert result.status == "abstain"
    assert result.failure_type == "low_score"
    assert "阈值" in result.reason


async def test_time_conflict_abstains_with_missing_constraint(store, cache, tenant, kb_id):
    result = await run_flow(store, cache, tenant, kb_id, "2024 年营业收入是多少？")
    assert result.status == "abstain"
    assert result.failure_type == "missing_entity"
    assert "2024" in result.reason


async def test_invalid_generation_output_falls_back_to_evidence(store, cache, tenant, kb_id):
    def handler(_question: str, _evidence: str):
        return {"claims": "not-an-array"}

    result = await run_flow(
        store,
        cache,
        tenant,
        kb_id,
        "2025 年第三季度营业收入是多少？",
        chat=ScriptedChat(handler),
    )
    assert result.status == "success"
    assert "[S1]" in result.answer
    assert "100" in result.answer


async def test_model_outage_abstains_without_5xx(store, cache, tenant, kb_id):
    result = await run_flow(
        store,
        cache,
        tenant,
        kb_id,
        "2025 年第三季度营业收入是多少？",
        break_embedding=True,
    )
    assert result.status == "abstain"
    assert result.answer is None
    assert result.failure_type == "upstream_error"


async def test_every_non_success_result_has_no_answer(store, cache, tenant, kb_id):
    """不变量：非 success 状态绝不携带答案（跨多条拒答路径）。"""
    questions = [
        "请解释量子纠缠实验装置的关键细节。",
        "2024 年营业收入是多少？",
    ]
    for question in questions:
        result = await run_flow(store, cache, tenant, kb_id, question)
        assert result.status != "success"
        assert result.answer is None
