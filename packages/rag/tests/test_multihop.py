"""两跳问答：比较定实体 → 取该实体其他属性。

这里守住的都是"宁可答不出"的边界：

- 只有"前半句比较 + 后半句取值"才拆两跳；
- 并列**实体**（"各季度营业收入分别是多少"）不拆——那是多句合成的地盘；
- 并列**属性**（"营业收入和净利润分别是多少"）要拆——那是合法的多属性第二跳；
- 前半句挑了两个极值（"毛利率最高、净利润最低"）不拆——没有唯一答案；
- 第二跳必须落在实体匹配的片段/句子里，否则跨季度串值；
- 第二跳找不到证据、或显式写了别的时间，就返回空答案由调用方拒答，
  绝不退回单跳答案冒充完整回答。
"""

import pytest

from evidence_reflective_rag import multihop
from evidence_reflective_rag.schemas import RetrievalHit, SourceLocation

QUARTERS = [
    (
        "# 2025年第一季度经营数据\n"
        "2025年第一季度营业收入为80万元。2025年第一季度毛利率为29%。2025年第一季度净利润为12万元。"
    ),
    (
        "# 2025年第二季度经营数据\n"
        "2025年第二季度营业收入为90万元。2025年第二季度毛利率为32%。2025年第二季度净利润为15万元。"
    ),
    (
        "# 2025年第三季度经营数据\n"
        "2025年第三季度营业收入为100万元。2025年第三季度毛利率为35%。2025年第三季度净利润为20万元。"
    ),
    (
        "# 2025年第四季度经营数据\n"
        "2025年第四季度营业收入为95万元。2025年第四季度毛利率为31%。2025年第四季度净利润为18万元。"
    ),
]


def _hits(texts=QUARTERS) -> list[RetrievalHit]:
    return [
        RetrievalHit(
            chunk_id=f"c{index}",
            text=text,
            contextual_text="doc",
            source=SourceLocation(document_id="d", start=0, end=len(text), section=None),
            dense_score=0.5,
            rank=index,
        )
        for index, text in enumerate(texts, start=1)
    ]


@pytest.mark.parametrize(
    "question",
    [
        "毛利率最高的季度，营业收入是多少？",
        "哪个季度毛利率最高，它的营业收入是多少？",
        "净利润最高的那个季度，它的营业收入是多少？",
        "毛利率最高的季度营业收入是多少？",
    ],
)
def test_detect_splits_comparison_and_follow_up(question):
    plan = multihop.detect(question)
    assert plan is not None
    assert plan.direction in {"max", "min"}
    assert plan.comparison_scope
    assert plan.followup


@pytest.mark.parametrize(
    "question",
    [
        "哪个季度毛利率最高？",  # 单跳比较
        "2025年第三季度毛利率是多少？",  # 普通取值
        "哪个季度毛利率最高，各季度营业收入分别是多少？",  # 并列实体
        "毛利率最高、净利润最低的那个季度，营业收入是多少？",  # 一句挑了两个极值
        "",
    ],
)
def test_detect_ignores_single_hop_multi_entity_and_ambiguous_questions(question):
    assert multihop.detect(question) is None


def test_detect_keeps_multi_attribute_follow_ups():
    """多属性第二跳是合法的："营业收入和净利润分别是多少"。"""
    plan = multihop.detect("毛利率最高的季度，营业收入和净利润分别是多少？")
    assert plan is not None
    assert plan.followup.startswith("营业收入和净利润")


def test_resolve_answers_both_hops_from_original_sentences():
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits())
    assert result is not None
    assert result.answer is not None
    lines = result.answer.splitlines()
    assert lines[0].startswith("2025年第三季度毛利率为35%。")
    assert lines[1].startswith("2025年第三季度营业收入为100万元。")
    assert result.winner.label == "第三季度"
    assert len(result.values) == 1 and result.values[0].attribute == "营业收入"


def test_resolve_answers_multiple_follow_up_attributes_in_asked_order():
    """一次取两个属性：按用户提问顺序出行，每行都是原文整句 + 自己的引用。"""
    plan = multihop.detect("毛利率最高的季度，净利润和营业收入分别是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits())
    assert result is not None
    assert result.answer is not None
    lines = result.answer.splitlines()
    assert [line.split("。")[0] for line in lines[1:]] == [
        "2025年第三季度净利润为20万元",
        "2025年第三季度营业收入为100万元",
    ]
    assert [item.attribute for item in result.values] == ["净利润", "营业收入"]


def test_resolve_follows_the_lowest_quarter_not_the_first_hit():
    """反向极值 + 第二跳：取最低季度（Q1）的营业收入，不能把 Q3 的值带出来。"""
    plan = multihop.detect("哪个季度毛利率最低，它的营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits())
    assert result is not None
    assert result.answer is not None
    assert "第一季度净利润为12万元" not in result.answer
    assert "第一季度毛利率为29%" in result.answer
    assert "第一季度营业收入为80万元。" in result.answer


def test_follow_up_matches_entity_aliases():
    """实体别名必须归一："Q3"、"第3季度"、"第三季度" 是同一个季度。"""
    texts = [
        "2025年第一季度毛利率为29%。2025年第一季度营业收入为80万元。",
        "2025Q2毛利率为32%。2025Q2营业收入为90万元。",
        "2025年第3季度毛利率为35%。2025年第3季度营业收入为100万元。",
    ]
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits(texts))
    assert result is not None
    assert result.answer is not None
    assert "第3季度营业收入为100万元" in result.answer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2025年第三季度", ["2025", "Q3"]),
        ("Q3", ["Q3"]),
        ("2025年第3季度", ["2025", "Q3"]),
        ("三季度", ["Q3"]),
        ("2024年度", ["2024"]),
        ("没有任何实体", []),
    ],
)
def test_entity_tokens_normalise_aliases(text, expected):
    assert multihop.entity_tokens(text) == expected


def test_follow_up_prefers_the_winning_chunk_for_the_same_entity():
    """同一季度分散在两个片段时，第二跳必须读第一跳胜出的那个片段。"""
    texts = [
        "2025年第三季度毛利率为29%。2025年第三季度营业收入为80万元。",
        "2025年第三季度毛利率为35%。2025年第三季度营业收入为100万元。",
    ]
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits(texts))
    assert result is not None
    assert result.answer is not None
    assert "营业收入为100万元" in result.answer
    assert result.values[0].citation == "S2"


def test_follow_up_is_restricted_to_the_winner_chunk():
    """实体抽不出来时，只能读第一跳命中的那个片段。"""
    texts = [
        "毛利率为35%。",
        "毛利率为29%。营业收入为100万元。",
    ]
    plan = multihop.detect("毛利率最高的那个季度，营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits(texts))
    # 胜出片段里没有营业收入 -> 宁可空答案，也不要拿另一片段的值顶上
    assert result is not None
    assert result.answer is None
    assert result.values == ()
    assert result.missing == ("营业收入",)


def test_missing_second_hop_returns_no_answer():
    """问的第二跳属性不在任何片段里：返回空答案，由调用方拒答。"""
    plan = multihop.detect("毛利率最高的季度，研发费用是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits())
    assert result is not None
    assert result.answer is None
    assert result.missing == ()
    assert "研发费用" in result.reason
    assert "hop2" in multihop.describe(result)


def test_follow_up_with_a_conflicting_period_is_rejected():
    """第二跳写了别的时间（2024 年），不能把 2025 年的值端上去。"""
    plan = multihop.detect("毛利率最高的季度，2024年的营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits())
    assert result is not None
    assert result.answer is None
    assert "2024" in result.reason


def test_follow_up_restating_the_same_period_is_accepted():
    plan = multihop.detect("毛利率最高的季度，第三季度的营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits())
    assert result is not None
    assert result.answer is not None
    assert "营业收入为100万元" in result.answer


def test_single_line_when_the_follow_up_asks_the_compared_attribute():
    """第二跳问的就是第一跳比较的属性：一行结论已经答到了。"""
    plan = multihop.detect("毛利率最高的季度，它的毛利率是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits())
    assert result is not None
    assert result.answer == result.first.headline
    assert result.values == ()


def test_first_hop_without_two_candidates_gives_up():
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    assert multihop.resolve(plan, _hits(QUARTERS[:1])) is None


def test_resolve_handles_empty_hits():
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    assert multihop.resolve(plan, []) is None


def test_describe_records_both_hops_for_trace():
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, _hits())
    assert result is not None
    detail = multihop.describe(result)
    assert "compared 4 candidates" in detail
    assert "营业收入=100万" in detail
