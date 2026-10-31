"""跨片段比较：识别比较意图、按单位分组取极值、可比项不足时放弃。

关键取舍都在这几条测试里：
- 只有"最高/最低 + 哪个"才触发（"最高值是多少"是普通取值问题）；
- 百分号与金额不能混比（35% 与 100万元 没有可比性）；
- 可比项少于 2 个必须返回 None——宁可答不出，也不要假装比较过。
"""

import pytest

from evidence_reflective_rag.comparison import compare, describe, detect
from evidence_reflective_rag.schemas import RetrievalHit, SourceLocation


def _hit(text: str, index: int) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=f"c{index}",
        text=text,
        contextual_text="doc",
        source=SourceLocation(document_id="d", start=0, end=len(text), section=None),
        dense_score=0.9,
        rank=index,
    )


QUARTERS = [
    _hit("# Q1\n2025年第一季度毛利率为29%。", 1),
    _hit("# Q2\n2025年第二季度毛利率为32%。", 2),
    _hit("# Q3\n2025年第三季度毛利率为35%。", 3),
    _hit("# Q4\n2025年第四季度毛利率为31%。", 4),
]


@pytest.mark.parametrize(
    ("question", "direction"),
    [
        ("哪个季度毛利率最高？", "max"),
        ("哪一季度毛利率最低？", "min"),
        ("四个季度里营业收入最大的是哪个？", "max"),
        ("哪个季度净利润最少？", "min"),
    ],
)
def test_detect_recognises_comparison_intent(question, direction):
    intent = detect(question)
    assert intent is not None
    assert intent.direction == direction


@pytest.mark.parametrize(
    "question",
    [
        "2025年第三季度毛利率是多少？",  # 普通取值
        "最高值是多少？",  # 没有"哪个"，不是选择题
        "毛利率最高的定义是什么？",
        "",
    ],
)
def test_detect_ignores_non_comparison_questions(question):
    assert detect(question) is None


def test_compare_picks_the_maximum_and_cites_it():
    result = compare("哪个季度毛利率最高？", QUARTERS)
    assert result is not None
    assert result.answer == "2025年第三季度毛利率为35%。 [S3]"
    assert result.winner.citation == "S3"
    assert len(result.ranked) == 4


def test_compare_picks_the_minimum():
    result = compare("哪个季度毛利率最低？", QUARTERS)
    assert result is not None
    assert "29%" in result.answer
    assert result.winner.citation == "S1"


def test_compare_ranks_all_candidates_for_explainability():
    result = compare("哪个季度毛利率最高？", QUARTERS)
    assert result is not None
    assert [item.display for item in result.ranked] == ["35%", "32%", "31%", "29%"]
    assert "compared 4 candidates" in describe(result)


def test_compare_converts_currency_units():
    """万元与亿元必须折算后才能比较。"""
    hits = [
        _hit("2024年年度营业收入为9000万元。", 1),
        _hit("2025年年度营业收入为1亿元。", 2),
    ]
    result = compare("哪一年营业收入最高？", hits)
    assert result is not None
    assert result.winner.citation == "S2"


def test_compare_refuses_to_mix_percent_and_currency():
    """百分比与金额不可比：只有一类有 2 个以上取值时才比较，否则放弃。"""
    hits = [
        _hit("2025年第三季度毛利率为35%。", 1),
        _hit("2025年第三季度营业收入为100万元。", 2),
    ]
    assert compare("哪个指标最高？", hits) is None


def test_compare_requires_at_least_two_candidates():
    hits = [_hit("2025年第三季度毛利率为35%。", 1)]
    assert compare("哪个季度毛利率最高？", hits) is None


def test_compare_ignores_facts_whose_attribute_is_not_in_the_question():
    """问题问的是毛利率，片段里的营收不能被拿来比较。"""
    hits = [
        _hit("2025年第三季度毛利率为35%。", 1),
        _hit("2025年第三季度营业收入为100万元。", 2),
        _hit("2025年第二季度营业收入为90万元。", 3),
    ]
    result = compare("哪个季度毛利率最高？", hits)
    assert result is None, "毛利率只有一条证据，不应退化成比较营收"


def test_compare_sentence_is_a_whole_original_sentence():
    """答案必须是原文整句，否则引用校验与事实校验都无从下手。"""
    result = compare("哪个季度毛利率最高？", QUARTERS)
    assert result is not None
    sentence = result.answer.rsplit(" [S", 1)[0]
    assert sentence in QUARTERS[2].text
    assert sentence.startswith("2025年第三季度")
