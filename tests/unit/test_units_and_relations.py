"""单元测试：数值单位绑定、关系词、派生请求完成度。

这三件事之前都不在运行时校验里：报告里两例误答——「问增长只交两句原文」与
「问年假结转却答年假天数」——系统都标了 success。评测能识别、运行时拦不住，
等于问题只被看见了没被解决。
"""

from __future__ import annotations

import pytest

from youju.domain.traceability import (
    check_request_coverage,
    extract_quantities,
    extract_request,
    verify_claims,
)
from youju.ports import Claim, Evidence, SourceRef

pytestmark = pytest.mark.unit

FINANCE = (
    "2025 年第三季度营业收入为 1120 万元。"
    "2025 年第四季度营业收入为 1280 万元。"
    "2025 年第三季度毛利率为 32.5%。"
    "一线城市每晚上限 600 元。"
    "差旅结束后须在 24 小时内提交报销单。"
)


def _evidence(text: str = FINANCE) -> Evidence:
    return Evidence(
        citation_id="S1",
        chunk_id="c1",
        text=text,
        source=SourceRef(document_id="d1", filename="f.md"),
        dense_score=0.9,
    )


def _verify(claim: Claim, text: str = FINANCE):
    return verify_claims([claim], [_evidence(text)], coverage_threshold=0.5, derived_tolerance=0.02)


# ---------------------------------------------------------------- 数值与单位


def test_quantity_boundaries_are_complete():
    """1160 不能被当成 160，1.60 也不能。数字边界错了，后面的单位校验全白做。"""
    values = [item.raw for item in extract_quantities("1160 万元、1.60 亿、160 万元")]
    assert values == ["1160", "1.60", "160"]


def test_quantity_extracts_unit_and_dimension():
    items = extract_quantities("毛利率 32.5%，上限 600 元，24 小时内，2 工作日")
    assert [item.dimension for item in items] == ["percent", "money", "count", "count"]
    assert [item.unit for item in items] == ["%", "元", "小时", "工作日"]
    # 已知边界：「2 个工作日」里的量词「个」会先被吃掉，单位记为「个」
    assert extract_quantities("2 个工作日")[0].unit == "个"


def test_money_unit_mismatch_is_rejected():
    """160 元 ≠ 160 万元：同一串数字、不同量纲。"""
    report = _verify(Claim("2025 年第三季度营业收入为 1120 元。", ("S1",)))
    assert not report.ok
    assert "不在引用片段中" in report.failures[0]


def test_explicit_money_conversion_is_accepted():
    """显式换算要放行：160 万元 ↔ 1600000 元 是同一个金额。"""
    report = _verify(Claim("2025 年第三季度营业收入为 11200000 元。", ("S1",)))
    assert report.ok, report.failures


def test_missing_unit_is_rejected_when_evidence_has_one():
    """答案省掉单位、引用里却有单位 → 单位无法确认，不放行。"""
    report = _verify(Claim("2025 年第三季度营业收入为 1120。", ("S1",)))
    assert not report.ok
    assert "缺少单位" in report.failures[0]


def test_percent_and_percentage_points_are_not_interchangeable():
    claim = Claim("2025 年第三季度毛利率为 32.5 个百分点。", ("S1",))
    report = _verify(claim)
    assert not report.ok
    assert "单位 个百分点 与引用不符" in report.failures[0]


# ---------------------------------------------------------------- 关系词


def test_relation_word_conflict_is_rejected():
    """「不超过 600 元」不能引「不低于 600 元」——数字一样，约束方向相反。"""
    text = "一线城市住宿标准不低于 600 元。"
    report = _verify(Claim("一线城市住宿上限不超过 600 元。", ("S1",)), text)
    assert not report.ok
    assert "关系词" in report.failures[0]


def test_relation_synonyms_are_accepted():
    """「最多」与「不超过」是同一类约束，不该误杀。"""
    text = "一线城市住宿上限不超过 600 元。"
    report = _verify(Claim("一线城市住宿最多 600 元。", ("S1",)), text)
    assert report.ok, report.failures


def test_relation_negated_modal_is_classified_as_forbidden():
    """「不可 / 不能」属于禁止而不是允许，不能被「可以 / 可」子串误判。"""
    report = _verify(Claim("该类费用可以报销 600 元。", ("S1",)), "该类费用不可报销 600 元。")
    assert not report.ok
    assert "关系词" in report.failures[0]


def test_relation_out_of_scope_is_not_guessed():
    """没有数字可绑的关系（「允许/禁止」）不在覆盖范围内，宁可不管也不乱判。"""
    text = "休息日加班优先安排调休。"
    report = _verify(Claim("休息日加班优先安排调休。", ("S1",)), text)
    assert report.ok, report.failures


# ---------------------------------------------------------------- 派生请求


@pytest.mark.parametrize(
    ("question", "kind", "direction"),
    [
        ("2025 年第四季度营业收入比第三季度增长多少？", "delta", "increase"),
        ("第三季度营业收入比第二季度少多少？", "delta", "decrease"),
        ("第四季度营业收入的增长率是多少？", "percentage", None),
        ("第四季度营业收入是多少？", None, None),
        ("2025 年第三季度毛利率是多少？", None, None),
    ],
)
def test_extract_request(question, kind, direction):
    spec = extract_request(question)
    if kind is None:
        assert spec is None
    else:
        assert spec is not None and (spec.kind, spec.direction) == (kind, direction)


def _delta_claim(text: str, *, left: str = "1280", right: str = "1120") -> Claim:
    return Claim(
        text=text,
        citations=("S1",),
        derived=True,
        derived_spec={
            "kind": "delta",
            "left_citation": "S1",
            "right_citation": "S1",
            "left_value": left,
            "right_value": right,
        },
    )


QUESTION = "2025 年第四季度营业收入比第三季度增长多少？"


def test_request_coverage_rejects_two_facts_instead_of_an_answer():
    """只交两期原文不算回答：这是报告里第一例误答。"""
    claims = [
        Claim("2025 年第三季度营业收入为 1120 万元。", ("S1",)),
        Claim("2025 年第四季度营业收入为 1280 万元。", ("S1",)),
    ]
    covered, reason = check_request_coverage(QUESTION, claims, [_evidence()], tolerance=0.02)
    assert not covered
    assert "没有给出派生结论" in reason


def test_request_coverage_accepts_correct_delta():
    covered, reason = check_request_coverage(
        QUESTION,
        [_delta_claim("第四季度营业收入比第三季度增长 160 万元。")],
        [_evidence()],
        tolerance=0.02,
    )
    assert covered, reason


def test_request_coverage_rejects_reversed_direction():
    """算成下降 160 万，数值对、方向反，也不能算回答。"""
    claim = _delta_claim("第四季度营业收入比第三季度下降 160 万元。", left="1120", right="1280")
    covered, reason = check_request_coverage(QUESTION, [claim], [_evidence()], tolerance=0.02)
    assert not covered
    assert "增长" in reason and "非正数" in reason


def test_percentage_request_requires_percent_unit():
    claim = Claim(
        text="营业收入增长率为 14.29。",
        citations=("S1",),
        derived=True,
        derived_spec={
            "kind": "percentage",
            "left_citation": "S1",
            "right_citation": "S1",
            "left_value": "1280",
            "right_value": "1120",
        },
    )
    report = verify_claims([claim], [_evidence()], coverage_threshold=0.5, derived_tolerance=0.02)
    assert not report.ok
    assert "%" in report.failures[0] or "百分点" in report.failures[0]


def test_request_coverage_accepts_matching_claim_after_other_derived_claim():
    """第一条派生是 delta、第二条才是 percentage 时，不能在第一条就提前判死。"""
    claims = [
        _delta_claim("第四季度营业收入比第三季度增长 160 万元。"),
        Claim(
            text="第四季度营业收入增长率为 14.29%。",
            citations=("S1",),
            derived=True,
            derived_spec={
                "kind": "percentage",
                "left_citation": "S1",
                "right_citation": "S1",
                "left_value": "1280",
                "right_value": "1120",
            },
        ),
    ]
    covered, reason = check_request_coverage(
        "第四季度营业收入的增长率是多少？", claims, [_evidence()], tolerance=0.02
    )
    assert covered, reason


def test_quantity_ignores_alphanumeric_identifiers():
    """P1 / P2 / Q3 / AB-12 这类编号里的数字不得被当成数量提取。"""
    source = "P1 故障 15 分钟内响应，P2 故障 2 小时内响应；Q3 型号 AB-12 交付 3 台。"
    items = extract_quantities(source)
    assert [(item.raw, item.unit) for item in items] == [
        ("15", "分钟"),
        ("2", "小时"),
        ("3", "台"),
    ]
    report = _verify(
        Claim("P1 故障 15 分钟内响应，P2 故障 2 小时内响应。", ("S1",)),
        source,
    )
    assert report.ok, report.failures
