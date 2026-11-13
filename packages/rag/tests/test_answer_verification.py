"""答案层与校验层：句子级抽取、证据门控、事实级数字校验、判分口径。

分工：
- ``answer``：从命中片段里挑"回答问题所需的最少整句"，并列诉求按要素各取一句；
- ``evidence``：门控——证据够不够（时间约束、值型检查、分差门槛、比较类豁免）；
- ``factcheck`` / ``verifier``：答案过引用格式、引用支撑、属性-数值绑定，派生结论走重算；
- ``scoring``：评测与回归共用的判据（事实多重集 + 每行必须有引用）。
"""

import asyncio

import pytest

from evidence_reflective_rag.answer import (
    AnswerSelector,
    ExtractiveAnswerClient,
    split_aspects,
    split_sentences,
)
from evidence_reflective_rag.evidence import EvidenceGate, EvidenceSetBuilder
from evidence_reflective_rag.factcheck import (
    check_claim,
    extract_facts,
    normalize_numbers,
    values_in,
)
from evidence_reflective_rag.schemas import (
    EvidenceDecisionType,
    EvidenceSet,
    RetrievalHit,
    RetrievalResult,
    SourceLocation,
    VerificationIssueType,
    VerificationStatus,
)
from evidence_reflective_rag.scoring import (
    answer_matches,
    citations_complete,
    rows_of,
    split_answer,
)
from evidence_reflective_rag.verifier import VerificationService


def answer_hit(chunk_id: str, text: str, rank: int) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        text=text,
        contextual_text="Document: doc.md | Section: demo",
        source=SourceLocation(document_id="doc_1", start=0, end=len(text), section=None),
        dense_score=0.9 - 0.05 * rank,
        rank=rank,
    )


def answer_evidence(*hits: RetrievalHit) -> EvidenceSet:
    return EvidenceSet(
        index_version_id="idx_1",
        selected_chunk_ids=[hit.chunk_id for hit in hits],
        hits=list(hits),
    )


def test_split_sentences_drops_headings_and_list_markers():
    text = "# 财务报告\n\n- 第一条结论。\n第二条结论！\n| a | b |"
    assert split_sentences(text) == ["第一条结论。", "第二条结论！"]


def test_selector_picks_the_sentence_that_answers_the_question():
    """证据里有三句不同主题，只应选与问题相关的那一句，并指向正确引用号。"""
    evidence = answer_evidence(
        answer_hit(
            "c1", "# 提前终止与违约责任\n\n任一方提前终止合同，应按照合同约定承担违约责任。", 1
        ),
        answer_hit("c2", "# 赔偿金额\n\n合同未约定提前终止后的具体赔偿金额。", 2),
        answer_hit("c3", "# 续约条款\n\n合同未约定自动续约期限。", 3),
    )
    answer = asyncio.run(ExtractiveAnswerClient().generate("合同约定的赔偿金额是多少？", evidence))
    assert "赔偿金额" in answer
    assert "自动续约" not in answer


def test_selector_keeps_negation_of_the_original_sentence():
    evidence = answer_evidence(answer_hit("c1", "合同未约定自动续约期限。", 1))
    answer = asyncio.run(ExtractiveAnswerClient().generate("合同是否规定自动续约期限？", evidence))
    assert answer == "合同未约定自动续约期限。 [S1]"


def test_selector_adds_second_sentence_only_when_it_covers_new_facts():
    """两句各自回答问题的一个方面（时间 + 数字）时应都选中。"""
    evidence = answer_evidence(
        answer_hit("c1", "2025年第三季度营业收入为100万元。", 1),
        answer_hit("c2", "2025年第三季度净利润为20万元。", 2),
    )
    answer = asyncio.run(
        ExtractiveAnswerClient().generate("2025年第三季度营业收入和净利润分别是多少？", evidence)
    )
    assert answer == "2025年第三季度营业收入为100万元。 [S1]\n2025年第三季度净利润为20万元。 [S2]"


def test_selector_respects_max_sentences():
    evidence = answer_evidence(
        answer_hit("c1", "2025年第三季度营业收入为100万元。", 1),
        answer_hit("c2", "2025年第三季度净利润为20万元。", 2),
    )
    answer = asyncio.run(
        ExtractiveAnswerClient(max_sentences=1).generate(
            "2025年第三季度营业收入和净利润分别是多少？", evidence
        )
    )
    assert answer.count("[S") == 1


def test_selector_prefers_sentence_matching_temporal_constraint():
    evidence = answer_evidence(
        answer_hit("c1", "2026年第一季度营业收入为200万元。", 1),
        answer_hit("c2", "2025年第三季度营业收入为100万元。", 2),
    )
    answer = asyncio.run(
        ExtractiveAnswerClient().generate("2025年第三季度营业收入是多少？", evidence)
    )
    assert answer == "2025年第三季度营业收入为100万元。 [S2]"


def test_selector_returns_empty_answer_when_no_sentence_matches():
    evidence = answer_evidence(answer_hit("c1", "# 目录\n\n", 1))
    answer = asyncio.run(ExtractiveAnswerClient().generate("营业收入是多少？", evidence))
    assert answer == "证据不足。"


def test_selector_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="max_sentences"):
        AnswerSelector(max_sentences=0)
    with pytest.raises(ValueError, match="min_score"):
        AnswerSelector(min_score=1.5)
    with pytest.raises(ValueError, match="score_ratio"):
        AnswerSelector(score_ratio=-0.1)
    with pytest.raises(ValueError, match="weights"):
        AnswerSelector(weights=(0.0, 0.0, 0.0, 0.0))


def test_selector_prefers_sentence_from_the_semantically_closer_chunk():
    """两句字面重叠相近时，应优先用语义分更高的片段里的句子。"""
    evidence = answer_evidence(
        answer_hit("c1", "一方违约应承担责任。", 1).model_copy(update={"dense_score": 0.45}),
        answer_hit("c2", "合同未约定自动续约期限。", 2).model_copy(update={"dense_score": 0.88}),
    )
    selected = AnswerSelector().select("合同是否约定自动续约期限？", evidence)
    assert selected[0].sentence == "合同未约定自动续约期限。"
    assert selected[0].dense == 0.88


def test_split_aspects_extracts_parallel_requests():
    assert split_aspects("2025年第三季度营业收入和净利润是多少？") == [
        "2025年第三季度营业收入",
        "净利润",
    ]
    assert split_aspects("毛利率与研发费用分别是多少？") == ["毛利率", "研发费用"]
    # 非并列问题不切分
    assert split_aspects("合同是否约定提前终止时需要承担违约责任？") == []


def test_multi_aspect_question_answers_each_aspect_with_its_own_citation():
    """并列诉求要各取一句，且引用指向各自的片段，而不是两句都在讲同一件事。"""
    evidence = answer_evidence(
        answer_hit("c1", "2025年第三季度毛利率为35%。", 1),
        answer_hit("c2", "2025年第三季度研发费用为8万元。", 2),
    )
    answer = asyncio.run(
        ExtractiveAnswerClient().generate("2025年第三季度毛利率和研发费用分别是多少？", evidence)
    )

    lines = answer.splitlines()
    assert len(lines) == 2
    assert "毛利率" in lines[0] and lines[0].endswith("[S1]")
    assert "研发费用" in lines[1] and lines[1].endswith("[S2]")


def test_multi_aspect_question_with_both_facts_in_one_sentence_stays_single():
    """两个诉求落在同一句时不应重复输出。"""
    evidence = answer_evidence(
        answer_hit("c1", "2025年第三季度营业收入为100万元，净利润为20万元。", 1)
    )
    answer = asyncio.run(
        ExtractiveAnswerClient().generate("2025年第三季度营业收入和净利润是多少？", evidence)
    )
    assert answer.count("[S1]") == 1
    assert len(answer.splitlines()) == 1


def evidence_hit(chunk_id, dense_score, rank):
    return RetrievalHit(
        chunk_id=chunk_id,
        text=f"text of {chunk_id}",
        contextual_text="Document: doc.txt | Section: Untitled",
        source=SourceLocation(document_id="doc_1", start=0, end=1, section=None),
        dense_score=dense_score,
        rank=rank,
    )


def evidence_set(hits, index_version_id="idx_1"):
    return EvidenceSetBuilder().build(
        RetrievalResult(index_version_id=index_version_id, hits=hits, query="q")
    )


def test_evidence_set_builder_preserves_rank_order_and_index():
    hits = [evidence_hit("chk_a", 0.9, 1), evidence_hit("chk_b", 0.5, 2)]
    evidence = EvidenceSetBuilder().build(
        RetrievalResult(index_version_id="idx_7", hits=hits, query="q")
    )
    assert evidence.index_version_id == "idx_7"
    assert evidence.selected_chunk_ids == ["chk_a", "chk_b"]
    assert evidence.hits == hits


def test_gate_retries_without_hits():
    decision = EvidenceGate().evaluate(evidence_set([]))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert decision.reason
    assert decision.missing_facts
    assert decision.confidence == 0.0


def test_gate_retries_on_low_top_score():
    decision = EvidenceGate(min_score=0.5).evaluate(evidence_set([evidence_hit("chk_a", 0.25, 1)]))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert "below threshold" in decision.reason
    assert decision.confidence == pytest.approx(0.25)


def test_gate_retries_when_hits_below_minimum():
    decision = EvidenceGate(min_hits=2).evaluate(evidence_set([evidence_hit("chk_a", 0.9, 1)]))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert "at least 2" in decision.reason


def test_gate_allows_answer_when_evidence_sufficient():
    evidence = evidence_set([evidence_hit("chk_a", 0.8, 1), evidence_hit("chk_b", 0.4, 2)])
    decision = EvidenceGate(min_score=0.5).evaluate(evidence)
    assert decision.decision is EvidenceDecisionType.ANSWER
    assert decision.confidence == pytest.approx(0.8)
    assert decision.missing_facts == []
    # 契约：evaluate 不改写传入的 EvidenceSet（Gate 审核对象即后续生成使用对象）
    assert evidence.selected_chunk_ids == ["chk_a", "chk_b"]
    assert [hit.chunk_id for hit in evidence.hits] == ["chk_a", "chk_b"]


def test_gate_retries_when_requested_year_is_missing_from_evidence():
    hit = evidence_hit("chk_finance", 0.8, 1).model_copy(
        update={"text": "2025年第三季度营业收入为100万元。"}
    )
    decision = EvidenceGate().evaluate(
        evidence_set([hit]), question="2027年第一季度营业收入是多少？"
    )

    assert decision.decision is EvidenceDecisionType.RETRY
    assert "2027" in decision.reason
    assert "Q1" in decision.reason
    # 原因里要保留问句的原写法：用户看到的是"2027年第一季度"，
    # 不是内部的归一 token "Q1"
    assert "2027年第一季度" in decision.reason


def test_gate_accepts_matching_year_and_quarter_in_chinese():
    hit = evidence_hit("chk_finance", 0.8, 1).model_copy(
        update={"text": "2025年第三季度营业收入为100万元。"}
    )
    decision = EvidenceGate().evaluate(evidence_set([hit]), question="2025年Q3营业收入是多少？")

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
    hits = [evidence_hit("chk_kw", 0.10, 1), evidence_hit("chk_sem", 0.80, 2)]
    decision = EvidenceGate(min_score=0.5).evaluate(evidence_set(hits))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert decision.confidence == pytest.approx(0.10)
    assert "below threshold" in decision.reason


def test_gate_still_retries_when_all_hits_are_weak():
    hits = [evidence_hit("chk_a", 0.10, 1), evidence_hit("chk_b", 0.15, 2)]
    decision = EvidenceGate(min_score=0.5).evaluate(evidence_set(hits))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert "below threshold" in decision.reason


def test_gate_retries_when_value_question_has_no_value_in_evidence():
    """值型问题（比例/地址）必须有值，否则语义相关≠答到了。"""
    hit = evidence_hit("chk_contract", 0.85, 1).model_copy(
        update={"text": "合同未约定提前终止后的具体赔偿金额。"}
    )
    decision = EvidenceGate().evaluate(evidence_set([hit]), question="合同约定的违约金比例是多少？")

    assert decision.decision is EvidenceDecisionType.RETRY
    assert "specific value" in decision.reason


def test_gate_skips_value_check_for_yes_no_questions():
    """是非问句问的是"有没有约定"，"未约定…"本身就是正确答案。"""
    hit = evidence_hit("chk_contract", 0.85, 1).model_copy(
        update={"text": "合同未约定提前终止后的具体赔偿金额。"}
    )
    decision = EvidenceGate().evaluate(
        evidence_set([hit]), question="合同是否约定提前终止后的具体赔偿金额？"
    )

    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_accepts_value_question_when_evidence_has_a_value():
    hit = evidence_hit("chk_finance", 0.85, 1).model_copy(
        update={"text": "2025年第三季度营业收入为100万元，净利润为20万元。"}
    )
    decision = EvidenceGate().evaluate(
        evidence_set([hit]), question="2025年第三季度营业收入是多少？"
    )

    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_value_check_can_be_disabled():
    hit = evidence_hit("chk_contract", 0.85, 1).model_copy(
        update={"text": "合同未约定提前终止后的具体赔偿金额。"}
    )
    gate = EvidenceGate(enable_value_check=False)
    decision = gate.evaluate(evidence_set([hit]), question="合同约定的违约金比例是多少？")

    assert decision.decision is EvidenceDecisionType.ANSWER


def _product_hits():
    return [
        evidence_hit("chk_x100", 0.85, 1).model_copy(
            update={"text": "星辰 X100 营业收入为400万元。"}
        ),
        evidence_hit("chk_x300", 0.80, 2).model_copy(
            update={"text": "星辰 X300 营业收入为300万元。"}
        ),
    ]


def test_gate_retries_when_requested_product_is_missing_from_evidence():
    """问 X900 却只召回 X100/X300：邻接型号的高相似度不等于「证据里有这个实体」。"""
    decision = EvidenceGate().evaluate(
        evidence_set(_product_hits()), question="星辰 X900 的营业收入是多少？"
    )

    assert decision.decision is EvidenceDecisionType.RETRY
    assert "X900" in decision.reason
    assert any("X900" in fact for fact in decision.missing_facts)


def test_gate_accepts_question_about_an_existing_product():
    """证据里确实有该型号时不能误拦。"""
    decision = EvidenceGate().evaluate(
        evidence_set(_product_hits()), question="星辰 X300 的营业收入是多少？"
    )

    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_product_constraint_ignores_questions_without_named_product():
    """比较类问题没有具体型号，实体约束不该影响它们。"""
    decision = EvidenceGate().evaluate(
        evidence_set(_product_hits()), question="哪个产品线的营业收入最高？"
    )

    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_retries_when_top_evidence_does_not_stand_out():
    """Top-1 与其余候选几乎并列时（"都沾边但都不对题"），应交给反思/拒答。"""
    hits = [
        evidence_hit("chk_a", 0.60, 1),
        evidence_hit("chk_b", 0.58, 2),
        evidence_hit("chk_c", 0.57, 3),
    ]
    decision = EvidenceGate(min_score=0.2, min_margin=0.14).evaluate(evidence_set(hits))
    assert decision.decision is EvidenceDecisionType.RETRY
    assert "margin" in decision.reason


def test_gate_accepts_when_top_evidence_clearly_leads():
    hits = [
        evidence_hit("chk_a", 0.80, 1),
        evidence_hit("chk_b", 0.45, 2),
        evidence_hit("chk_c", 0.40, 3),
    ]
    decision = EvidenceGate(min_score=0.2, min_margin=0.14).evaluate(evidence_set(hits))
    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_margin_check_can_be_disabled():
    hits = [evidence_hit("chk_a", 0.60, 1), evidence_hit("chk_b", 0.58, 2)]
    decision = EvidenceGate(min_score=0.2, min_margin=0.0).evaluate(evidence_set(hits))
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
        evidence_hit("chk_a", 0.14, 1).model_copy(
            update={"text": "2025年第三季度营业收入为100万元。"}
        ),
        evidence_hit("chk_b", 0.05, 2),
    ]
    question = "2025年第三季度营业收入是多少？"
    decision_under_semantic = semantic_gate.evaluate(evidence_set(hits), question=question)
    decision_under_deterministic = deterministic_gate.evaluate(
        evidence_set(hits), question=question
    )
    assert decision_under_semantic.decision is EvidenceDecisionType.RETRY
    assert decision_under_deterministic.decision is EvidenceDecisionType.ANSWER


def test_gate_for_unknown_backend_falls_back_to_main_gate(container):
    assert container.evidence_gate_for(None) is container.evidence_gate
    assert container.evidence_gate_for("openai-compatible") is container.evidence_gate


def test_gate_skips_margin_check_for_multi_aspect_questions():
    """并列诉求本来就要求多个片段同时相关，分数天然接近，不能按"谁一枝独秀"判。"""
    hits = [
        evidence_hit("chk_a", 0.409, 1).model_copy(update={"text": "2025年第三季度毛利率为35%。"}),
        evidence_hit("chk_b", 0.408, 2).model_copy(
            update={"text": "2025年第三季度研发费用为8万元。"}
        ),
        evidence_hit("chk_c", 0.408, 3),
    ]
    decision = EvidenceGate(min_score=0.12, min_margin=0.14).evaluate(
        evidence_set(hits), question="毛利率和研发费用分别是多少？"
    )
    assert decision.decision is EvidenceDecisionType.ANSWER


def test_gate_still_applies_margin_to_single_aspect_questions():
    hits = [
        evidence_hit("chk_a", 0.409, 1).model_copy(update={"text": "2025年第三季度毛利率为35%。"}),
        evidence_hit("chk_b", 0.408, 2),
        evidence_hit("chk_c", 0.408, 3),
    ]
    decision = EvidenceGate(min_score=0.12, min_margin=0.14).evaluate(
        evidence_set(hits), question="2025年第三季度毛利率是多少？"
    )
    assert decision.decision is EvidenceDecisionType.RETRY


# ---------------------------------------------------------------- 归一化
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("继续有效三年", "继续有效3年"),
        ("持续超过三十日", "持续超过30日"),
        ("五个工作日内", "5个工作日内"),
        ("一百二十万元", "120万元"),
        # 非量词语境的中文数字不能动："一般/一致/万一"
        ("一般情况", "一般情况"),
        ("一致同意", "一致同意"),
        ("以防万一", "以防万一"),
        # LLM 常输出"120 万元"，单位前的空格必须合并，否则单位会被切掉
        ("营收为 120 万元", "营收为 120万元"),
        ("毛利率为 35 ％", "毛利率为 35%"),
        ("金额为 1,000 元", "金额为 1000元"),
    ],
)
def test_normalize_numbers(text, expected):
    assert normalize_numbers(text) == expected


# ---------------------------------------------------------------- 抽取


def test_values_in_ignores_years_and_quarters():
    """年份/季度属于时间约束，不能混进事实数值，否则每句话都会多一条假报警。"""
    assert values_in("2025年第三季度营业收入为100万元") == ["100万"]


def test_values_in_normalizes_chinese_numerals():
    # 数值 token 只认金额与百分比单位；"年"这类量词不进入 token，靠数字区分
    assert values_in("保密义务继续有效三年") == ["3"]


@pytest.mark.parametrize(
    ("text", "attribute"),
    [
        ("2025年第三季度毛利率为35%", "毛利率"),
        ("2025年第三季度研发费用为8万元", "研发费用"),
        ("公司前五大客户收入占比约为60%", "五大客户收入占比"),
        ("保密义务在合同终止后继续有效3年", "同终止后继续有效"),
    ],
)
def test_attribute_before_stops_at_time_phrases_and_cues(text, attribute):
    facts = extract_facts(text)
    assert facts, text
    assert facts[0].attribute == attribute


def test_extract_facts_returns_one_fact_per_number():
    facts = extract_facts("毛利率为35%，研发费用为8万元")
    assert [(fact.attribute, fact.value) for fact in facts] == [
        ("毛利率", "35%"),
        ("研发费用", "8万"),
    ]


def test_extract_facts_skips_years():
    facts = extract_facts("2025年第三季度毛利率为35%")
    assert len(facts) == 1
    assert facts[0].value == "35%"


# ---------------------------------------------------------------- 一致性


FACTCHECK_CHUNK = (
    "2025年第三季度毛利率为35%。"
    "2025年第三季度研发费用为8万元。"
    "保密义务在合同终止后继续有效三年。"
    "甲方应在合同签署后五个工作日内支付首期款项人民币50万元。"
)


def test_correct_claims_pass():
    for claim in [
        "2025年第三季度毛利率为35%",
        "2025年第三季度研发费用为8万元",
        "保密义务在合同终止后继续有效三年",
        "甲方应在合同签署后五个工作日内支付首期款项人民币50万元",
    ]:
        assert check_claim(claim, FACTCHECK_CHUNK) == [], claim


def test_number_attached_to_the_wrong_attribute_is_rejected():
    """核心场景：两个数字都在证据里，但配错了属性。

    旧实现只查"值是否出现"，这种错误必然漏过。
    """
    issues = check_claim("2025年第三季度毛利率为8万元", FACTCHECK_CHUNK)
    assert len(issues) == 1
    assert issues[0].attribute == "毛利率"
    assert issues[0].claimed == "8万"
    assert "35%" in issues[0].supported
    assert "毛利率" in issues[0].reason


def test_wrong_chinese_numeral_is_rejected():
    issues = check_claim("保密义务在合同终止后继续有效五年", FACTCHECK_CHUNK)
    assert len(issues) == 1
    assert issues[0].claimed == "5"
    assert "3" in issues[0].supported


def test_equivalent_units_are_accepted():
    """100万元 与 100万 是同一个值；8元 与 8万元 不是。"""
    assert check_claim("首期款项为50万元", FACTCHECK_CHUNK) == []
    assert check_claim("首期款项为500万元", FACTCHECK_CHUNK) != []


def test_value_missing_from_evidence_is_reported():
    issues = check_claim("2025年第三季度毛利率为53%", FACTCHECK_CHUNK)
    assert len(issues) == 1


def test_bare_number_without_attribute_falls_back_to_existence_check():
    """没有可锚定的属性词时退回存在性检查，避免解析失败就误报。"""
    assert check_claim("共 35%", FACTCHECK_CHUNK) == []
    assert check_claim("共 77%", FACTCHECK_CHUNK) != []


def test_attribute_absent_from_chunk_falls_back_to_existence_check():
    """属性词被改写（引用里没有同样的词）时不做强判断，只查值是否存在。"""
    assert check_claim("净资产收益率为35%", FACTCHECK_CHUNK) == []


def test_claim_without_numbers_is_ignored():
    assert check_claim("合同未约定自动续约期限", FACTCHECK_CHUNK) == []


def test_multiple_facts_report_each_inconsistency():
    issues = check_claim("毛利率为8万元，研发费用为35%", FACTCHECK_CHUNK)
    assert len(issues) == 2


def test_same_sentence_with_two_attributes_is_not_cross_matched():
    """一句话里有两个属性时，值不能互相借用（按句子取值的老做法会漏掉这种错）。"""
    chunk = "2025年第三季度营收为100万元，成本为60万元。"
    assert check_claim("2025年第三季度营收为100万元", chunk) == []

    issues = check_claim("2025年第三季度营收为60万元", chunk)
    assert len(issues) == 1
    assert issues[0].claimed == "60万"
    assert "100万" in issues[0].supported


Q3_TEXT = "2025 年第三季度营收为 100 万元。"
Q1_TEXT = "2026 年第一季度营收为 120 万元。"


def verifier_hit(chunk_id, text, dense_score, rank):
    return RetrievalHit(
        chunk_id=chunk_id,
        text=text,
        contextual_text="Document: report.txt | Section: revenue",
        source=SourceLocation(document_id="doc_1", start=0, end=len(text), section="revenue"),
        dense_score=dense_score,
        rank=rank,
    )


def verifier_evidence():
    hits = [
        verifier_hit("chk_1", Q3_TEXT, 0.9, 1),
        verifier_hit("chk_2", Q1_TEXT, 0.6, 2),
    ]
    return EvidenceSet(index_version_id="idx_1", selected_chunk_ids=["chk_1", "chk_2"], hits=hits)


def _verify(answer):
    return VerificationService().verify(answer, verifier_evidence())


def test_invalid_citation_id_is_reported():
    report = _verify(f"{Q3_TEXT}[S99]")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.INVALID_CITATION
    )
    assert issue.citation_ids == ["S99"]
    assert "outside the current evidence set" in issue.reason


def test_malformed_citation_format_is_reported():
    report = _verify(f"{Q3_TEXT}[3]")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.INVALID_CITATION
    )
    assert issue.citation_ids == ["3"]
    assert "not a valid [Sx]" in issue.reason


def test_claim_without_citation_is_unsupported():
    report = _verify("公司经营表现良好。")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.UNSUPPORTED_CLAIM
    )
    assert "no citation" in issue.reason


def test_claim_cited_but_not_supported_is_unsupported():
    report = _verify("公司经营表现良好。[S1]")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.UNSUPPORTED_CLAIM
    )
    assert issue.citation_ids == ["S1"]
    assert issue.chunk_ids == ["chk_1"]
    assert "not supported" in issue.reason


def test_numeric_mismatch_is_reported():
    report = _verify("2025 年第三季度营收为 120 万元。[S1]")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.NUMERIC_MISMATCH
    )
    assert issue.citation_ids == ["S1"]
    assert issue.chunk_ids == ["chk_1"]
    assert "120万" in issue.reason
    assert all(i.issue_type is not VerificationIssueType.TEMPORAL_MISMATCH for i in report.issues)


def test_temporal_mismatch_is_reported():
    report = _verify("2026 年第一季度营收为 100 万元。[S1]")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.TEMPORAL_MISMATCH
    )
    assert "2026" in issue.reason
    assert "第一季度" in issue.reason
    assert all(i.issue_type is not VerificationIssueType.NUMERIC_MISMATCH for i in report.issues)


def test_valid_answer_passes_with_verified_citations():
    answer = f"{Q3_TEXT}[S1]\n{Q1_TEXT}[S2]"
    report = _verify(answer)
    assert report.status is VerificationStatus.PASS
    assert report.issues == []
    assert len(report.claims) == 2
    assert report.claims[0].citation_ids == ["S1"]
    assert report.claims[1].citation_ids == ["S2"]
    assert report.verified_citation_ids == ["S1", "S2"]


def test_insufficient_evidence_sentence_is_exempt():
    report = _verify("证据不足。")
    assert report.status is VerificationStatus.PASS
    assert report.claims == []
    assert report.issues == []


def test_report_is_serializable_and_created_at_is_set():
    report = _verify(f"{Q3_TEXT}[S1]")
    payload = report.model_dump(mode="json")
    assert payload["status"] == "pass"
    assert payload["created_at"]


def test_number_attached_to_the_wrong_attribute_fails_verification():
    """两个数字都在同一引用片段里，但配错了属性——旧实现（子串存在性）必然漏过。

    证据：2025 年第三季度营收为 100 万元，成本为 60 万元。
    答案：2025 年第三季度营收为 60 万元。 [S1]     <- 数字都在证据里，但是错的
    """
    text = "2025 年第三季度营收为 100 万元，成本为 60 万元。"
    evidence = EvidenceSet(
        index_version_id="idx_1",
        selected_chunk_ids=["chk_1"],
        hits=[verifier_hit("chk_1", text, 0.9, 1)],
    )

    report = VerificationService().verify("2025 年第三季度营收为 60 万元。 [S1]", evidence)

    assert report.status is VerificationStatus.FAIL
    issue = next(
        item for item in report.issues if item.issue_type is VerificationIssueType.NUMERIC_MISMATCH
    )
    assert "营收" in issue.reason
    assert "100万" in issue.reason
    assert "60万" in issue.reason


def test_correct_numbers_still_pass_after_fact_check():
    text = "2025 年第三季度营收为 100 万元，成本为 60 万元。"
    evidence = EvidenceSet(
        index_version_id="idx_1",
        selected_chunk_ids=["chk_1"],
        hits=[verifier_hit("chk_1", text, 0.9, 1)],
    )

    report = VerificationService().verify("2025 年第三季度营收为 100 万元。 [S1]", evidence)

    assert report.status is VerificationStatus.PASS


def test_wrong_chinese_numeral_is_caught():
    """中文数字（三年 / 五年）以前完全不在检查范围内。"""
    text = "保密义务在合同终止后继续有效三年。"
    evidence = EvidenceSet(
        index_version_id="idx_1",
        selected_chunk_ids=["chk_1"],
        hits=[verifier_hit("chk_1", text, 0.9, 1)],
    )

    report = VerificationService().verify("保密义务在合同终止后继续有效五年。 [S1]", evidence)

    assert report.status is VerificationStatus.FAIL
    assert any(
        issue.issue_type is VerificationIssueType.NUMERIC_MISMATCH for issue in report.issues
    )


# ---------------------------------------------------------------- 派生结论（区间比较）
DELTA_EVIDENCE_TEXT = "2025年第三季度营业收入为100万元。2025年第二季度营业收入为90万元。"


def _delta_evidence():
    hits = [verifier_hit("chk_d", DELTA_EVIDENCE_TEXT, 0.9, 1)]
    return EvidenceSet(index_version_id="idx_d", selected_chunk_ids=["chk_d"], hits=hits)


def _verify_delta(answer, derived):
    return VerificationService().verify(answer, _delta_evidence(), derived=derived)


def test_derived_delta_line_passes_when_it_recomputes():
    """差值与百分比不在原文里：从引用片段重算对得上就通过。"""
    line = "第三季度营业收入较第二季度增长10万元，增幅11.11%。"
    answer = (
        "2025年第三季度营业收入为100万元。 [S1]\n"
        "2025年第二季度营业收入为90万元。 [S1]\n"
        f"{line} [S1]"
    )
    report = _verify_delta(answer, [line])
    assert report.status is VerificationStatus.PASS, [issue.reason for issue in report.issues]


def test_derived_delta_line_fails_when_the_numbers_do_not_recompute():
    """生成端算错、或有人改了答案里的数：重算对不上必须判失败。"""
    wrong = "第三季度营业收入较第二季度增长30万元，增幅33.33%。"
    answer = (
        "2025年第三季度营业收入为100万元。 [S1]\n"
        "2025年第二季度营业收入为90万元。 [S1]\n"
        f"{wrong} [S1]"
    )
    report = _verify_delta(answer, [wrong])
    assert report.status is VerificationStatus.FAIL
    assert any(
        issue.issue_type is VerificationIssueType.NUMERIC_MISMATCH for issue in report.issues
    )


def test_derived_line_is_not_checked_by_plain_numeric_matching():
    """派生行必须走重算，而不是"数字必须在引用里逐字出现"——
    后者会把正确的差值判成错误（证据里根本没有 10 万这个数）。"""
    line = "第三季度营业收入较第二季度增长10万元，增幅11.11%。"
    answer = f"{line} [S1]"
    report = _verify_delta(answer, [line])
    assert report.status is VerificationStatus.PASS


def test_split_answer_separates_facts_and_citations():
    facts, citations = split_answer("毛利率为35%。 [S1]\n研发费用为8万元。 [S2]")
    assert facts == ["毛利率为35%。", "研发费用为8万元。"]
    assert citations == ["S1", "S2"]


def test_split_answer_ignores_blank_lines():
    facts, citations = split_answer("\n\n A。 [S1]\n\n")
    assert facts == ["A。"]
    assert citations == ["S1"]


def test_split_answer_handles_none():
    assert split_answer(None) == ([], [])


def test_answer_matches_ignores_line_order_and_citation_numbers():
    """多句答案的行序与引用编号会随检索排序变化，不能算差异。"""
    assert answer_matches("A。 [S2]\nB。 [S1]", "B。 [S9]\nA。 [S3]")


def test_answer_matches_requires_every_fact_to_carry_a_citation():
    assert not answer_matches("A。 [S1]\nB。", "A。 [S1]\nB。 [S2]")


def test_answer_matches_counts_facts_not_citations():
    """同一句写两遍仍然是两条事实，不能靠重复引用冒充。"""
    assert not answer_matches("A。 [S1]\nA。 [S1]", "A。 [S1]")


def test_rows_of_pairs_each_fact_with_its_own_citations():
    """行级配对：比较明细行会引用多个片段，事实与引用必须按行绑定。"""
    rows = rows_of("第三季度毛利率为35%。 [S3]\n比较明细：第三季度 35%，第二季度 32%。 [S3][S2]")
    assert rows == [
        ("第三季度毛利率为35%。", ["S3"]),
        ("比较明细：第三季度 35%，第二季度 32%。", ["S3", "S2"]),
    ]


def test_answer_matches_accepts_multi_citation_rows():
    """明细行覆盖多个来源是合法形态：引用总数可以多于事实条数。"""
    expected = "第三季度毛利率为35%。 [S1]\n比较明细：第三季度 35%，第二季度 32%。 [S2]"
    actual = "第三季度毛利率为35%。 [S3]\n比较明细：第三季度 35%，第二季度 32%。 [S3][S1]"
    assert answer_matches(actual, expected)


def test_citations_complete_requires_a_citation_on_every_row():
    assert citations_complete("A。 [S1]\nB。 [S2][S3]")
    assert not citations_complete("A。 [S1]\nB。")
    assert not citations_complete(None)


def test_answer_matches_is_exact_on_fact_text():
    """抽取式答案是原文整句，宽松匹配会掩盖真实回归。"""
    assert not answer_matches("毛利率为36%。 [S1]", "毛利率为35%。 [S1]")


def test_answer_matches_rejects_extra_sentence():
    assert not answer_matches("A。 [S1]\nB。 [S2]", "A。 [S1]")


def test_answer_matches_accepts_abstain_cases():
    assert answer_matches(None, None)
    assert answer_matches("", None)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (None, "A。 [S1]"),
        ("A。 [S1]", None),
    ],
)
def test_answer_matches_rejects_route_mismatch(actual, expected):
    assert not answer_matches(actual, expected)


def test_comparison_questions_skip_the_cosine_score_gate():
    """比较/两跳/区间比较不看余弦分数：归一化余弦可能为负，任何正阈值都会误杀。

    实测：降级到字符 n-gram 时「哪个季度毛利率最高」的 top1 是 -0.004，
    旧实现把它和阈值 0.0 比，直接判「证据不足」。
    """
    gate = EvidenceGate(min_score=0.12)
    hit = evidence_hit("chk_negative", -0.004, 1).model_copy(
        update={"text": "2025年第三季度毛利率为35%。"}
    )

    comparison = gate.evaluate(evidence_set([hit]), question="哪个季度毛利率最高？")
    assert comparison.decision is EvidenceDecisionType.ANSWER

    # 普通问题仍要过分数门槛
    plain = gate.evaluate(evidence_set([hit]), question="2025年第三季度毛利率是多少？")
    assert plain.decision is EvidenceDecisionType.RETRY
