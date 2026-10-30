import pytest

from evidence_reflective_rag.evidence import EvidenceGate, EvidenceSetBuilder
from evidence_reflective_rag.schemas import (
    EvidenceDecisionType,
    RetrievalHit,
    RetrievalResult,
    SourceLocation,
)


def _hit(chunk_id, dense_score, rank):
    return RetrievalHit(
        chunk_id=chunk_id,
        text=f"text of {chunk_id}",
        contextual_text="Document: doc.txt | Section: Untitled",
        source=SourceLocation(document_id="doc_1", start=0, end=1, section=None),
        dense_score=dense_score,
        rank=rank,
    )


def _evidence(hits, index_version_id="idx_1"):
    return EvidenceSetBuilder().build(
        RetrievalResult(index_version_id=index_version_id, hits=hits, query="q")
    )


def test_evidence_set_builder_preserves_rank_order_and_index():
    hits = [_hit("chk_a", 0.9, 1), _hit("chk_b", 0.5, 2)]
    evidence = EvidenceSetBuilder().build(
        RetrievalResult(index_version_id="idx_7", hits=hits, query="q")
    )
    assert evidence.index_version_id == "idx_7"
    assert evidence.selected_chunk_ids == ["chk_a", "chk_b"]
    assert evidence.hits == hits


def test_gate_retries_without_hits():
    decision = EvidenceGate().evaluate(_evidence([]))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert decision.reason
    assert decision.missing_facts
    assert decision.confidence == 0.0


def test_gate_retries_on_low_top_score():
    decision = EvidenceGate(min_score=0.5).evaluate(_evidence([_hit("chk_a", 0.25, 1)]))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert "below threshold" in decision.reason
    assert decision.confidence == pytest.approx(0.25)


def test_gate_retries_when_hits_below_minimum():
    decision = EvidenceGate(min_hits=2).evaluate(_evidence([_hit("chk_a", 0.9, 1)]))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert "at least 2" in decision.reason


def test_gate_allows_answer_when_evidence_sufficient():
    evidence = _evidence([_hit("chk_a", 0.8, 1), _hit("chk_b", 0.4, 2)])
    decision = EvidenceGate(min_score=0.5).evaluate(evidence)
    assert decision.decision is EvidenceDecisionType.ANSWER
    assert decision.confidence == pytest.approx(0.8)
    assert decision.missing_facts == []
    # 契约：evaluate 不改写传入的 EvidenceSet（Gate 审核对象即后续生成使用对象）
    assert evidence.selected_chunk_ids == ["chk_a", "chk_b"]
    assert [hit.chunk_id for hit in evidence.hits] == ["chk_a", "chk_b"]


def test_gate_retries_when_requested_year_is_missing_from_evidence():
    hit = _hit("chk_finance", 0.8, 1).model_copy(
        update={"text": "2025年第三季度营业收入为100万元。"}
    )
    decision = EvidenceGate().evaluate(_evidence([hit]), question="2027年第一季度营业收入是多少？")

    assert decision.decision is EvidenceDecisionType.RETRY
    assert "2027" in decision.reason
    assert "Q1" in decision.reason


def test_gate_accepts_matching_year_and_quarter_in_chinese():
    hit = _hit("chk_finance", 0.8, 1).model_copy(
        update={"text": "2025年第三季度营业收入为100万元。"}
    )
    decision = EvidenceGate().evaluate(_evidence([hit]), question="2025年Q3营业收入是多少？")

    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="min_score"):
        EvidenceGate(min_score=1.5)
    with pytest.raises(ValueError, match="min_hits"):
        EvidenceGate(min_hits=0)


def test_gate_uses_best_dense_score_across_hits():
    """混合检索下 rank 1 可能是关键词命中、语义较弱；门控应看全部命中里的最高语义分。"""
    hits = [_hit("chk_kw", 0.10, 1), _hit("chk_sem", 0.80, 2)]
    decision = EvidenceGate(min_score=0.5).evaluate(_evidence(hits))
    assert decision.decision is EvidenceDecisionType.ANSWER
    assert decision.confidence == pytest.approx(0.8)


def test_gate_still_retries_when_all_hits_are_weak():
    hits = [_hit("chk_a", 0.10, 1), _hit("chk_b", 0.15, 2)]
    decision = EvidenceGate(min_score=0.5).evaluate(_evidence(hits))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert "below threshold" in decision.reason


def test_gate_retries_when_value_question_has_no_value_in_evidence():
    """值型问题（比例/地址）必须有值，否则语义相关≠答到了。"""
    hit = _hit("chk_contract", 0.85, 1).model_copy(
        update={"text": "合同未约定提前终止后的具体赔偿金额。"}
    )
    decision = EvidenceGate().evaluate(_evidence([hit]), question="合同约定的违约金比例是多少？")

    assert decision.decision is EvidenceDecisionType.RETRY
    assert "specific value" in decision.reason


def test_gate_skips_value_check_for_yes_no_questions():
    """是非问句问的是"有没有约定"，"未约定…"本身就是正确答案。"""
    hit = _hit("chk_contract", 0.85, 1).model_copy(
        update={"text": "合同未约定提前终止后的具体赔偿金额。"}
    )
    decision = EvidenceGate().evaluate(
        _evidence([hit]), question="合同是否约定提前终止后的具体赔偿金额？"
    )

    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_accepts_value_question_when_evidence_has_a_value():
    hit = _hit("chk_finance", 0.85, 1).model_copy(
        update={"text": "2025年第三季度营业收入为100万元，净利润为20万元。"}
    )
    decision = EvidenceGate().evaluate(_evidence([hit]), question="2025年第三季度营业收入是多少？")

    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_value_check_can_be_disabled():
    hit = _hit("chk_contract", 0.85, 1).model_copy(
        update={"text": "合同未约定提前终止后的具体赔偿金额。"}
    )
    gate = EvidenceGate(enable_value_check=False)
    decision = gate.evaluate(_evidence([hit]), question="合同约定的违约金比例是多少？")

    assert decision.decision is EvidenceDecisionType.ANSWER
