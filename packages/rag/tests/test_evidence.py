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
    # 原因里要保留问句的原写法：用户看到的是"2027年第一季度"，
    # 不是内部的归一 token "Q1"
    assert "2027年第一季度" in decision.reason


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


def test_gate_judges_the_rank_one_evidence_only():
    """门控看的是即将交给生成的第一条证据。

    早期版本取"全部命中的最高分"，会被语料里某条无关但字面重合的片段抬高，
    使库外问题也能蒙过门控；现在只看 rank 1。
    """
    hits = [_hit("chk_kw", 0.10, 1), _hit("chk_sem", 0.80, 2)]
    decision = EvidenceGate(min_score=0.5).evaluate(_evidence(hits))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert decision.confidence == pytest.approx(0.10)
    assert "below threshold" in decision.reason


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


def test_gate_retries_when_top_evidence_does_not_stand_out():
    """Top-1 与其余候选几乎并列时（"都沾边但都不对题"），应交给反思/拒答。"""
    hits = [_hit("chk_a", 0.60, 1), _hit("chk_b", 0.58, 2), _hit("chk_c", 0.57, 3)]
    decision = EvidenceGate(min_score=0.2, min_margin=0.14).evaluate(_evidence(hits))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert "margin" in decision.reason


def test_gate_accepts_when_top_evidence_clearly_leads():
    hits = [_hit("chk_a", 0.80, 1), _hit("chk_b", 0.45, 2), _hit("chk_c", 0.40, 3)]
    decision = EvidenceGate(min_score=0.2, min_margin=0.14).evaluate(_evidence(hits))
    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_margin_check_can_be_disabled():
    hits = [_hit("chk_a", 0.60, 1), _hit("chk_b", 0.58, 2)]
    decision = EvidenceGate(min_score=0.2, min_margin=0.0).evaluate(_evidence(hits))
    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_rejects_invalid_margin():
    with pytest.raises(ValueError, match="min_margin"):
        EvidenceGate(min_margin=1.5)


def test_gate_threshold_follows_the_vector_space_actually_used(tmp_path):
    """阈值必须按检索实际用的向量空间取，而不是按当前配置的 provider。

    配置成语义后端、索引却是确定性建的时候，用 0.20 会把 0.14 的正确证据判成不足。
    """
    from evidence_reflective_rag.config import Settings
    from evidence_reflective_rag.container import Container

    semantic_container = Container(
        Settings(
            data_dir=tmp_path / "semantic",
            embedding_provider="ollama",
            embedding_model="qwen3-embedding:0.6b",
            embedding_dimensions=1024,
            llm_api_key=None,
        )
    )
    deterministic_gate = semantic_container.evidence_gate_for("deterministic")
    semantic_gate = semantic_container.evidence_gate_for("ollama")

    assert deterministic_gate.min_score < semantic_gate.min_score, (
        semantic_container.settings.embedding_provider,
        semantic_container.settings.evidence_min_score,
        semantic_container.settings.embedding_dimensions,
    )
    assert deterministic_gate.min_margin < semantic_gate.min_margin

    # 证据里带值，避免触发"值型问题必须有值"这条独立规则
    hits = [
        _hit("chk_a", 0.14, 1).model_copy(update={"text": "2025年第三季度营业收入为100万元。"}),
        _hit("chk_b", 0.05, 2),
    ]
    question = "2025年第三季度营业收入是多少？"
    decision_under_semantic = semantic_gate.evaluate(_evidence(hits), question=question)
    decision_under_deterministic = deterministic_gate.evaluate(_evidence(hits), question=question)
    assert decision_under_semantic.decision is EvidenceDecisionType.RETRY
    assert decision_under_deterministic.decision is EvidenceDecisionType.ANSWER


def test_gate_for_unknown_backend_falls_back_to_main_gate(container):
    assert container.evidence_gate_for(None) is container.evidence_gate
    assert container.evidence_gate_for("openai-compatible") is container.evidence_gate


def test_gate_skips_margin_check_for_multi_aspect_questions():
    """并列诉求本来就要求多个片段同时相关，分数天然接近，不能按"谁一枝独秀"判。"""
    hits = [
        _hit("chk_a", 0.409, 1).model_copy(update={"text": "2025年第三季度毛利率为35%。"}),
        _hit("chk_b", 0.408, 2).model_copy(update={"text": "2025年第三季度研发费用为8万元。"}),
        _hit("chk_c", 0.408, 3),
    ]
    decision = EvidenceGate(min_score=0.12, min_margin=0.14).evaluate(
        _evidence(hits), question="毛利率和研发费用分别是多少？"
    )
    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_still_applies_margin_to_single_aspect_questions():
    hits = [
        _hit("chk_a", 0.409, 1).model_copy(update={"text": "2025年第三季度毛利率为35%。"}),
        _hit("chk_b", 0.408, 2),
        _hit("chk_c", 0.408, 3),
    ]
    decision = EvidenceGate(min_score=0.12, min_margin=0.14).evaluate(
        _evidence(hits), question="2025年第三季度毛利率是多少？"
    )
    assert decision.decision is EvidenceDecisionType.RETRY
