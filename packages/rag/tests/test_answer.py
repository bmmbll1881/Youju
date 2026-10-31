import asyncio

import pytest

from evidence_reflective_rag.answer import (
    AnswerSelector,
    ExtractiveAnswerClient,
    split_aspects,
    split_sentences,
)
from evidence_reflective_rag.schemas import EvidenceSet, RetrievalHit, SourceLocation


def _hit(chunk_id: str, text: str, rank: int) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        text=text,
        contextual_text="Document: doc.md | Section: demo",
        source=SourceLocation(document_id="doc_1", start=0, end=len(text), section=None),
        dense_score=0.9 - 0.05 * rank,
        rank=rank,
    )


def _evidence(*hits: RetrievalHit) -> EvidenceSet:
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
    evidence = _evidence(
        _hit("c1", "# 提前终止与违约责任\n\n任一方提前终止合同，应按照合同约定承担违约责任。", 1),
        _hit("c2", "# 赔偿金额\n\n合同未约定提前终止后的具体赔偿金额。", 2),
        _hit("c3", "# 续约条款\n\n合同未约定自动续约期限。", 3),
    )
    answer = asyncio.run(ExtractiveAnswerClient().generate("合同约定的赔偿金额是多少？", evidence))
    assert "赔偿金额" in answer
    assert "自动续约" not in answer


def test_selector_keeps_negation_of_the_original_sentence():
    evidence = _evidence(_hit("c1", "合同未约定自动续约期限。", 1))
    answer = asyncio.run(ExtractiveAnswerClient().generate("合同是否规定自动续约期限？", evidence))
    assert answer == "合同未约定自动续约期限。 [S1]"


def test_selector_adds_second_sentence_only_when_it_covers_new_facts():
    """两句各自回答问题的一个方面（时间 + 数字）时应都选中。"""
    evidence = _evidence(
        _hit("c1", "2025年第三季度营业收入为100万元。", 1),
        _hit("c2", "2025年第三季度净利润为20万元。", 2),
    )
    answer = asyncio.run(
        ExtractiveAnswerClient().generate("2025年第三季度营业收入和净利润分别是多少？", evidence)
    )
    assert answer == "2025年第三季度营业收入为100万元。 [S1]\n2025年第三季度净利润为20万元。 [S2]"


def test_selector_respects_max_sentences():
    evidence = _evidence(
        _hit("c1", "2025年第三季度营业收入为100万元。", 1),
        _hit("c2", "2025年第三季度净利润为20万元。", 2),
    )
    answer = asyncio.run(
        ExtractiveAnswerClient(max_sentences=1).generate(
            "2025年第三季度营业收入和净利润分别是多少？", evidence
        )
    )
    assert answer.count("[S") == 1


def test_selector_prefers_sentence_matching_temporal_constraint():
    evidence = _evidence(
        _hit("c1", "2026年第一季度营业收入为200万元。", 1),
        _hit("c2", "2025年第三季度营业收入为100万元。", 2),
    )
    answer = asyncio.run(
        ExtractiveAnswerClient().generate("2025年第三季度营业收入是多少？", evidence)
    )
    assert answer == "2025年第三季度营业收入为100万元。 [S2]"


def test_selector_returns_empty_answer_when_no_sentence_matches():
    evidence = _evidence(_hit("c1", "# 目录\n\n", 1))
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
    evidence = _evidence(
        _hit("c1", "一方违约应承担责任。", 1).model_copy(update={"dense_score": 0.45}),
        _hit("c2", "合同未约定自动续约期限。", 2).model_copy(update={"dense_score": 0.88}),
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
    evidence = _evidence(
        _hit("c1", "2025年第三季度毛利率为35%。", 1),
        _hit("c2", "2025年第三季度研发费用为8万元。", 2),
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
    evidence = _evidence(_hit("c1", "2025年第三季度营业收入为100万元，净利润为20万元。", 1))
    answer = asyncio.run(
        ExtractiveAnswerClient().generate("2025年第三季度营业收入和净利润是多少？", evidence)
    )
    assert answer.count("[S1]") == 1
    assert len(answer.splitlines()) == 1
