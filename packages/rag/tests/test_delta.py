"""区间比较：差值 + 百分比，以及"算出来的数怎么校验"。

关键取舍都在这里：

- 方向按**事实**走：问"增长多少"但数据是下降，就答下降（不顺着提问编方向）；
- 基期为零 / 为负 → 不给百分比，明确注记（负基期的"增长率"没有公认口径）；
- 单位不同（% vs 金额）→ 拒答，百分比与金额不能相减；
- 百分比指标的差值是"个百分点"，相对增幅另算——两者混为一谈是最常见的口径错误；
- 校验不走字面匹配：从引用片段**重算**，对不上就报错。
"""

import pytest

from evidence_reflective_rag import delta
from evidence_reflective_rag.schemas import RetrievalHit, SourceLocation

QUARTERS = [
    "2025年第一季度营业收入为80万元。2025年第一季度毛利率为29%。",
    "2025年第二季度营业收入为90万元。2025年第二季度毛利率为32%。",
    "2025年第三季度营业收入为100万元。2025年第三季度毛利率为35%。",
    "2025年第四季度营业收入为95万元。2025年第四季度毛利率为31%。",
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
        "第三季度比第二季度营业收入增长多少？",
        "第三季度营业收入比第二季度增长百分之多少？",
        "第四季度毛利率比第三季度高多少？",
        "第二季度比第三季度营业收入下降多少？",
    ],
)
def test_detect_recognises_interval_comparisons(question):
    plan = delta.detect(question)
    assert plan is not None
    assert (plan.left.text, plan.right.text) in {
        ("第三季度", "第二季度"),
        ("第四季度", "第三季度"),
        ("第二季度", "第三季度"),
    }


@pytest.mark.parametrize(
    "question",
    [
        "2025年第三季度营业收入是多少？",  # 没有比较词
        "第三季度比第二季度营业收入是多少？",  # 没有增减词
        "哪个季度毛利率最高？",  # 极值比较，不是区间比较
        "第三季度。",  # 没有可比对象
    ],
)
def test_detect_ignores_non_interval_questions(question):
    assert delta.detect(question) is None


def test_detect_needs_exactly_two_entities():
    assert delta.detect("第一季度比第二季度比第三季度的营业收入增长多少？") is None


def test_compute_reports_growth_with_difference_and_percentage():
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    outcome = delta.compute(plan, _hits())
    result = outcome.result
    assert result is not None
    assert result.direction == "增长"
    assert result.diff_text == "10万元"
    assert result.pct == pytest.approx(11.11, abs=0.01)


def test_compute_follows_the_data_when_the_question_assumes_growth():
    """问"增长多少"但数据是下降：答案必须说下降，不能顺着提问编方向。"""
    plan = delta.detect("第二季度比第三季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, _hits()).result
    assert result is not None
    assert result.direction == "下降"
    assert result.pct == pytest.approx(10.0, abs=0.01)


def test_percentage_attributes_report_points_and_relative_change():
    """毛利率 31% vs 35%：差 4 个百分点，相对降幅 11.43%。"""
    plan = delta.detect("第四季度毛利率比第三季度高多少？")
    assert plan is not None
    result = delta.compute(plan, _hits()).result
    assert result is not None
    assert result.diff_text == "4个百分点"
    assert result.pct_text == "相对降幅11.43%"


def test_equal_values_render_as_flat():
    hits = _hits(
        [
            "2025年第二季度营业收入为100万元。",
            "2025年第三季度营业收入为100万元。",
        ]
    )
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, hits).result
    assert result is not None
    assert result.direction == "持平"
    assert result.pct is None
    assert "持平" in result.derived_line()
    assert "差值为零" in result.derived_line()


def test_zero_base_skips_the_percentage():
    """基期为零：增幅无意义，只报差值并注明原因。"""
    hits = _hits(
        [
            "2025年第二季度营业收入为0万元。",
            "2025年第三季度营业收入为100万元。",
        ]
    )
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, hits).result
    assert result is not None
    assert result.pct is None
    assert "基期为零" in result.note
    assert "不计增幅" in result.derived_line()


def test_negative_base_skips_the_percentage():
    """负基期（亏损）：-30 万到 20 万，增幅是 +166% 还是 -166% 没有公认口径。"""
    hits = _hits(
        [
            "2025年第一季度净利润为-30万元。",
            "2025年第二季度净利润为20万元。",
        ]
    )
    plan = delta.detect("第二季度比第一季度净利润增长多少？")
    assert plan is not None
    result = delta.compute(plan, hits).result
    assert result is not None
    assert result.pct is None
    assert "基期为负" in result.note
    assert result.diff_text == "50万元"


def test_uncomparable_units_are_refused():
    hits = _hits(["2025年第二季度毛利为32%。", "2025年第三季度毛利为100万元。"])
    plan = delta.detect("第三季度比第二季度毛利增长多少？")
    assert plan is not None
    outcome = delta.compute(plan, hits)
    assert outcome.result is None
    assert "different units" in outcome.reason


def test_same_entity_on_both_sides_is_refused():
    plan = delta.detect("第三季度比第三季度营业收入增长多少？")
    assert plan is not None
    outcome = delta.compute(plan, _hits())
    assert outcome.result is None
    assert "same entity" in outcome.reason


def test_missing_side_names_what_is_missing():
    plan = delta.detect("第三季度比第五季度营业收入增长多少？")
    if plan is None:  # 第五季度不是合法季度实体，直接识别失败也算合理
        return
    outcome = delta.compute(plan, _hits())
    assert outcome.result is None
    assert "第五季度" in outcome.reason


def test_multiple_attributes_are_refused():
    plan = delta.detect("第三季度比第二季度营业收入和毛利率增长多少？")
    assert plan is not None
    outcome = delta.compute(plan, _hits())
    assert outcome.result is None
    assert "several attributes" in outcome.reason


def test_answer_keeps_sources_and_the_derived_line():
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, _hits()).result
    assert result is not None
    lines = result.answer().splitlines()
    assert lines[0].startswith("2025年第三季度营业收入为100万元。")
    assert lines[1].startswith("2025年第二季度营业收入为90万元。")
    assert lines[2].startswith("第三季度营业收入较第二季度增长10万元，增幅11.11%。")
    assert "[S3]" in lines[2] and "[S2]" in lines[2]


def test_both_periods_may_live_in_the_same_chunk():
    """两期落在同一个片段里：两条来源句都保留，引用指向同一个 [S1]。"""
    hits = _hits(["2025年第三季度营业收入为100万元。2025年第二季度营业收入为90万元。"])
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, hits).result
    assert result is not None
    lines = result.source_lines()
    assert len(lines) == 2
    assert all(line.endswith("[S1]") for line in lines)
    assert result.citations() == ("S1",)


CHUNK = "2025年第三季度营业收入为100万元。2025年第二季度营业收入为90万元。"
GOOD = "第三季度营业收入较第二季度增长10万元，增幅11.11%。"


def test_verify_accepts_a_correct_derived_line():
    assert delta.verify_line(GOOD, CHUNK) == []


def test_verify_rejects_a_wrong_difference():
    problems = delta.verify_line("第三季度营业收入较第二季度增长12万元，增幅11.11%。", CHUNK)
    assert problems and "does not match" in problems[0]


def test_verify_rejects_a_wrong_percentage():
    problems = delta.verify_line("第三季度营业收入较第二季度增长10万元，增幅20%。", CHUNK)
    assert any("percentage" in problem for problem in problems)


def test_verify_rejects_a_flat_claim_when_values_differ():
    problems = delta.verify_line("第三季度营业收入较第二季度持平，差值为零。", CHUNK)
    assert problems and "flat" in problems[0]


def test_verify_rejects_a_false_base_note():
    problems = delta.verify_line(
        "第三季度营业收入较第二季度增长10万元（基期为零，不计增幅）。", CHUNK
    )
    assert any("base period is zero" in problem for problem in problems)


def test_verify_rejects_unparseable_derived_text():
    assert delta.verify_line("第三季度营业收入比第二季度好看一些。", CHUNK) == [
        "derived claim does not match a known delta format"
    ]


def test_parse_line_roundtrips_the_rendered_text():
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, _hits()).result
    assert result is not None
    parsed = delta.parse_line(result.derived_line(), "营业收入")
    assert parsed is not None
    assert parsed.left_text == "第三季度"
    assert parsed.right_text == "第二季度"
    assert parsed.diff == pytest.approx(100000)
    assert parsed.pct == pytest.approx(11.11, abs=0.01)


# ---------------------------------------------------------------- 排名区间比较（第一名 vs 第二名）


def test_detect_rank_needs_second_place_wording():
    assert delta.detect_rank("毛利率最高的季度比第二名高多少？") is not None
    assert delta.detect_rank("哪个季度净利润最高，比第二名高多少？") is not None
    # 点名了具体实体：不是排名比较，交给普通区间比较/各自拒答
    assert delta.detect_rank("第三季度毛利率比第二名高多少？") is None
    assert delta.detect_rank("毛利率最高的季度是多少？") is None
    assert delta.detect_rank("第三季度比第二季度营业收入增长多少？") is None


def test_compute_ranked_answers_first_vs_second():
    plan = delta.detect_rank("毛利率最高的季度比第二名高多少？")
    assert plan is not None
    result = delta.compute_ranked(plan, _hits()).result
    assert result is not None
    assert result.left.label == "第三季度"
    assert result.right.label == "第二季度"
    assert result.diff_text == "3个百分点"
    assert result.pct_text == "相对增幅9.38%"


def test_compute_ranked_refuses_with_fewer_than_two_values():
    plan = delta.detect_rank("毛利率最高的季度比第二名高多少？")
    assert plan is not None
    outcome = delta.compute_ranked(plan, _hits(QUARTERS[:1]))
    assert outcome.result is None
    assert "two comparable values" in outcome.reason


def test_resolve_routes_rank_first_and_pair_second():
    ranked = delta.resolve("毛利率最高的季度比第二名高多少？", _hits())
    assert ranked is not None and ranked[0] == "rank"
    paired = delta.resolve("第三季度比第二季度营业收入增长多少？", _hits())
    assert paired is not None and paired[0] == "pair"
    assert delta.resolve("第三季度营业收入是多少？", _hits()) is None


def test_is_interval_only_classifies():
    assert delta.is_interval("毛利率最高的季度比第二名高多少？")
    assert delta.is_interval("第三季度比第二季度营业收入增长多少？")
    assert not delta.is_interval("第三季度营业收入是多少？")
