"""问题形态 ↔ 断言形态：是非题必须有判定，整段答案不能完全跑题。

这一层刻意不含 NLI/蕴含判断。它只认句式稳定的问法，认不出来就不加限制——
判断「答案与问题语义是否相关」需要蕴含模型，那是另一个量级的失败面与不可复现性，
不是这一轮要解决的问题。
"""

from __future__ import annotations

import pytest

from youju.domain.traceability import (
    check_answer_shape,
    check_request_coverage,
    is_yes_no,
    key_terms,
)
from youju.ports import Claim

pytestmark = pytest.mark.unit


def claims(*texts: str) -> list[Claim]:
    return [Claim(text=text, citations=("S1",), derived=False) for text in texts]


@pytest.mark.parametrize(
    "question",
    [
        "年假可以结转到下一年吗？",
        "试用期内是否享有年假？",
        "差旅报销能否用电子发票？",
        "休息日加班可以只给调休不给加班费吗",
        "合同评审需不需要法务参与？",
        "P1 故障算不算重大事故？",
    ],
)
def test_yes_no_questions_are_detected(question):
    assert is_yes_no(question)


@pytest.mark.parametrize(
    "question",
    [
        "2025 年第四季度营业收入是多少？",
        "一线城市住宿每晚上限是多少？",
        "差旅结束后多久内要提交报销单？",
        "200 万元以上合同由谁评审？",
        "核心服务的月度可用性承诺是什么？",
        "第三季度营业收入的增长率是多少？",
        "入职满五年有几天年假？",
    ],
)
def test_non_yes_no_questions_are_not_misdetected(question):
    """「什么」以「么」结尾、「是多少」以「少」结尾，都不能被当成是非题。"""
    assert not is_yes_no(question)


def test_yes_no_answer_with_only_related_facts_is_incomplete():
    """真实抽检里的第二例误答：问「能否结转」，答「有 5 天年假」。"""
    ok, reason = check_answer_shape("年假可以结转到下一年吗？", claims("入职满一年享有 5 天年假。"))
    assert not ok
    assert "判定" in reason


@pytest.mark.parametrize(
    "answer",
    [
        "年假不可以结转到下一年，当年有效。",
        "年假当年有效，不能结转。",
        "不可以。",
        "年假不予结转，未使用部分当年清零。",
    ],
)
def test_yes_no_answer_with_judgement_is_accepted(answer):
    """同义改写必须都放行：只认判定词，不要求复述提问用词。"""
    ok, _ = check_answer_shape("年假可以结转到下一年吗？", claims(answer))
    assert ok


def test_off_topic_long_answer_is_rejected():
    ok, reason = check_answer_shape(
        "年假可以结转到下一年吗？",
        claims("休息日加班优先安排调休，确实无法调休的按日工资两倍支付加班费。"),
    )
    assert not ok
    assert "主题不符" in reason


def test_terse_answer_is_exempt_from_topic_coverage():
    """短答案（「不可以」「需要」）本来就不重复问题里的名词，不该因此判错。"""
    ok, _ = check_answer_shape("差旅报销能否用电子发票？", claims("可以。"))
    assert ok


def test_compute_questions_are_left_to_request_coverage():
    """计算题由 check_request_coverage 负责，形态校验不重复判、也不抢它的归因。"""
    question = "第三季度比第二季度增长多少？"
    ok, _ = check_answer_shape(question, claims("第三季度 100 万元，第二季度 90 万元。"))
    assert ok
    ok, reason = check_request_coverage(
        question, claims("第三季度 100 万元，第二季度 90 万元。"), [], tolerance=0.02
    )
    assert not ok
    assert "没有给出派生结论" in reason


def test_key_terms_drop_function_words_and_numbers():
    terms = key_terms("2025 年是否可以申请年假？")
    assert "年假" in terms
    assert "可以" not in terms and "是否" not in terms
    assert all(not term.isdigit() for term in terms)


def test_shape_check_does_not_reject_ordinary_fact_answers():
    """普通事实题不受影响：这条是防「收紧成误拒」的回归。"""
    ok, _ = check_answer_shape(
        "一线城市住宿每晚上限是多少？",
        claims("一线城市住宿费每晚上限为 600 元。"),
    )
    assert ok


# ---------------------------------------------------------------- 「文档未明确规定」


def evidence(text: str, citation_id: str = "S1"):
    from youju.ports import Evidence, SourceRef

    return Evidence(
        citation_id=citation_id,
        chunk_id=f"chunk-{citation_id}",
        text=text,
        source=SourceRef(document_id="doc", filename="a.md"),
        dense_score=0.9,
        fused_score=0.03,
    )


def test_unspecified_is_accepted_when_evidence_really_has_no_rule():
    """证据里只有「当年有效」，没有「不可结转」——如实说没规定，比硬给判定更可信。"""
    ok, _ = check_answer_shape(
        "年假可以结转到下一年吗？",
        claims("文档仅写明「年假当年有效」，未明确规定能否结转至下一年。"),
        [evidence("员工入职满一年享有 5 天带薪年假。年假当年有效。")],
    )
    assert ok


def test_unspecified_is_rejected_when_evidence_does_state_the_rule():
    """证据里写着「不得结转」却说「未明确」= 拿未明确当挡箭牌，必须拦住。"""
    ok, reason = check_answer_shape(
        "年假可以结转到下一年吗？",
        claims("文档未明确规定年假能否结转。"),
        [evidence("年假当年有效，不得结转至下一年。")],
    )
    assert not ok
    assert "判定" in reason


def test_plain_facts_are_still_rejected_even_when_unspecified_is_allowed():
    """「未明确」这条出口不能顺手放过「只答了天数」。"""
    ok, _ = check_answer_shape(
        "年假可以结转到下一年吗？",
        claims("入职满一年享有 5 天年假。"),
        [evidence("员工入职满一年享有 5 天带薪年假。年假当年有效。")],
    )
    assert not ok


def test_unspecified_is_not_an_answer_to_a_fact_question():
    """事实题没有「未明确规定」这个选项：该按证据作答，答不了就返回空断言让门控拒答。"""
    ok, reason = check_answer_shape(
        "一线城市住宿每晚上限是多少？",
        claims("文档未明确规定住宿费报销标准。"),
        [evidence("一线城市住宿上限为 600 元。")],
    )
    assert not ok
    assert reason == "证据不足以直接回答该问题"


def test_unspecified_echoing_question_modal_still_checks_evidence():
    """「未明确规定是否可以……」复述了提问里的「可以」，不能绕过强判定词检查。"""
    ok, reason = check_answer_shape(
        "年假可以结转到下一年吗？",
        claims("文档未明确规定年假是否可以结转。"),
        [evidence("年假当年有效，不得结转至下一年。")],
    )
    assert not ok
    assert "判定" in reason

    ok_silent, _ = check_answer_shape(
        "年假可以结转到下一年吗？",
        claims("文档未明确规定年假是否可以结转。"),
        [evidence("员工入职满一年享有 5 天带薪年假。年假当年有效。")],
    )
    assert ok_silent


def test_rejection_points_at_the_evidence_to_read():
    """拒答不是黑箱：要告诉用户哪条证据提到了关键词、但没给判定。"""
    ok, reason = check_answer_shape(
        "年假可以结转到下一年吗？",
        claims("入职满一年享有 5 天年假。"),
        [evidence("员工入职满一年享有 5 天带薪年假。年假当年有效。", "S1")],
    )
    assert not ok
    assert "S1" in reason and "未明确规定" in reason
