"""答案判分（事实集合 + 引用完整性）。

判分口径同时被 ``react-agent eval`` 与 demo 回归测试使用，写错会让评测失去意义：
过于严格会把正确结果判失败（引用编号随排序变化），过于宽松会掩盖真实回归。
"""

import pytest

from evidence_reflective_rag.scoring import (
    answer_matches,
    citations_complete,
    rows_of,
    split_answer,
)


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
