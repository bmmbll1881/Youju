"""E2E：问「增长多少」时，只交原文不再算成功。

这是真实抽检里第一例误答：两期数据都被引用支撑、校验全过，但用户没拿到那个差值。
现在运行时会判定 `incomplete_answer` 并拒答（而不是把两句原文当答案返回）。
"""

from __future__ import annotations

import pytest

from tests.support import ScriptedChat, make_dependencies, make_settings
from youju.domain.pipeline import IngestionPipeline, QAPipeline

pytestmark = pytest.mark.e2e

GROWTH_QUESTION = "第三季度营业收入比第二季度增长多少？"
RATE_QUESTION = "第三季度营业收入的增长率是多少？"

DOC = """# 经营数据

## 营业收入

2025 年第三季度营业收入为 100 万元。
2025 年第二季度营业收入为 90 万元。
"""

TWO_FACTS = {
    "claims": [
        {"text": "2025 年第三季度营业收入为 100 万元。", "citations": ["S1"], "derived": False},
        {"text": "2025 年第二季度营业收入为 90 万元。", "citations": ["S1"], "derived": False},
    ]
}

DELTA_OK = {
    "claims": [
        {
            "text": "第三季度营业收入比第二季度增长 10 万元。",
            "citations": ["S1"],
            "derived": True,
            "derived_spec": {
                "kind": "delta",
                "left_citation": "S1",
                "right_citation": "S1",
                "left_value": "100",
                "right_value": "90",
            },
        }
    ]
}

DELTA_REVERSED = {
    "claims": [
        {
            "text": "第三季度营业收入比第二季度下降 10 万元。",
            "citations": ["S1"],
            "derived": True,
            "derived_spec": {
                "kind": "delta",
                "left_citation": "S1",
                "right_citation": "S1",
                "left_value": "90",
                "right_value": "100",
            },
        }
    ]
}

RATE_OK = {
    "claims": [
        {
            "text": "第三季度营业收入环比增长率为 11.11%。",
            "citations": ("S1",),
            "derived": True,
            "derived_spec": {
                "kind": "percentage",
                "left_citation": "S1",
                "right_citation": "S1",
                "left_value": "100",
                "right_value": "90",
            },
        }
    ]
}


def _handler(payload: dict):
    def handler(_question: str, _evidence: str) -> dict:
        return payload

    return handler


async def _ask(store, cache, tenant, kb_id, question: str, payload: dict, *, document: str = DOC):
    settings = make_settings(child_target_chars=64, parent_target_chars=256)
    deps = make_dependencies(
        settings, store=store, cache=cache, chat=ScriptedChat(_handler(payload))
    )
    try:
        await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", document.encode())
        return await QAPipeline(deps).answer(tenant.context, question, kb_id)
    finally:
        await deps.models.aclose()


async def test_two_facts_do_not_count_as_an_answer(store, cache, tenant, kb_id):
    result = await _ask(store, cache, tenant, kb_id, GROWTH_QUESTION, TWO_FACTS)
    assert result.status == "abstain"
    assert result.failure_type == "incomplete_answer"
    assert result.answer is None
    assert "没有给出派生结论" in (result.reason or "")
    # 证据仍然返回：用户能看到「差在哪」，而不是黑箱拒答
    assert result.evidence


async def test_correct_delta_is_accepted(store, cache, tenant, kb_id):
    result = await _ask(store, cache, tenant, kb_id, GROWTH_QUESTION, DELTA_OK)
    assert result.status == "success"
    assert "10" in (result.answer or "") and "万元" in (result.answer or "")


async def test_reversed_direction_is_not_accepted(store, cache, tenant, kb_id):
    """数值对、方向反：不能算回答。"""
    result = await _ask(store, cache, tenant, kb_id, GROWTH_QUESTION, DELTA_REVERSED)
    assert result.status == "abstain"
    assert result.failure_type == "incomplete_answer"
    assert "非正数" in (result.reason or "")


async def test_percentage_request_needs_percent_unit(store, cache, tenant, kb_id):
    result = await _ask(store, cache, tenant, kb_id, RATE_QUESTION, RATE_OK)
    assert result.status == "success"
    assert "%" in (result.answer or "") or "百分点" in (result.answer or "")


# ---------------------------------------------------------------- 是非题要有判定

LEAVE_QUESTION = "年假可以结转到下一年吗？"

LEAVE_DOC = """# 员工手册

## 年假

入职满一年享有 5 天年假。
年假当年有效，不结转至下一年。
"""

# 真实抽检里的第二例误答：断言全部有引用支撑、数值也对，但答的是「有几天」，
# 用户问的是「能不能结转」——这不是错答，是没答。
LEAVE_WRONG_FACTS = {
    "claims": [
        {"text": "入职满一年享有 5 天年假。", "citations": ["S1"], "derived": False},
    ]
}

LEAVE_CORRECT = {
    "claims": [
        {"text": "年假当年有效，不能结转至下一年。", "citations": ["S1"], "derived": False},
    ]
}


async def test_yes_no_question_rejects_related_facts(store, cache, tenant, kb_id):
    result = await _ask(
        store, cache, tenant, kb_id, LEAVE_QUESTION, LEAVE_WRONG_FACTS, document=LEAVE_DOC
    )
    assert result.status == "abstain"
    assert result.failure_type == "incomplete_answer"
    assert result.answer is None
    assert "判定" in (result.reason or "")
    # 证据仍返回：能看出「模型答的是另一件事」
    assert result.evidence


async def test_yes_no_question_accepts_paraphrased_judgement(store, cache, tenant, kb_id):
    """同义改写必须放行：只要给出判定，不要求复述提问用词。"""
    result = await _ask(
        store, cache, tenant, kb_id, LEAVE_QUESTION, LEAVE_CORRECT, document=LEAVE_DOC
    )
    assert result.status == "success"
    assert "不能结转" in (result.answer or "")


# ---------------------------------------------------------------- 「文档未明确规定」

# 真实语料的写法：只写「年假当年有效」，没有任何一句说明能否结转。
SILENT_DOC = """# 员工手册

## 年假

员工入职满一年享有 5 天带薪年假；满三年 10 天；满五年 15 天。年假当年有效。
"""

SILENT_ANSWER = {
    "claims": [
        {"text": "文档未明确规定年假能否结转至下一年。", "citations": ["S1"], "derived": False},
    ]
}

# 语料明确写了「不得结转」，这时再说「未明确规定」就是拿它当挡箭牌。
EXPLICIT_DOC = """# 员工手册

## 年假

员工入职满一年享有 5 天带薪年假。年假当年有效，不得结转至下一年。
"""


async def test_unspecified_is_accepted_when_document_is_really_silent(store, cache, tenant, kb_id):
    """文档没写就必须说「没写」：这比硬给「可以/不可以」更可信，也比拒答更有用。"""
    result = await _ask(
        store, cache, tenant, kb_id, LEAVE_QUESTION, SILENT_ANSWER, document=SILENT_DOC
    )
    assert result.status == "success"
    assert "未明确规定" in (result.answer or "")
    assert result.citations


async def test_unspecified_is_rejected_when_document_states_the_rule(store, cache, tenant, kb_id):
    result = await _ask(
        store, cache, tenant, kb_id, LEAVE_QUESTION, SILENT_ANSWER, document=EXPLICIT_DOC
    )
    assert result.status == "abstain"
    assert result.failure_type == "incomplete_answer"
