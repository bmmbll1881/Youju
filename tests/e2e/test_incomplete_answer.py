"""E2E：问句没被回答时不算成功（真实抽检里两例误答的管线级回归）。

两例误答都是「断言全部有引用支撑、数值也对，但没回答提问」：问「增长多少」只交了两期
原文，问「能否结转」答的是「有几天年假」。判定规则本身由 `unit/test_units_and_relations.py`
与 `unit/test_answer_shape.py` 逐条覆盖；这里只验证管线把判定接进
`status` / `failure_type` / `reason`，并且拒答时证据照旧返回、`answer` 一定为空。
"""

from __future__ import annotations

import pytest

from tests.support import ScriptedChat, make_dependencies, make_settings, unique
from youju.domain.pipeline import IngestionPipeline, QAPipeline

pytestmark = pytest.mark.e2e

GROWTH_QUESTION = "第三季度营业收入比第二季度增长多少？"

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


async def test_derived_request_needs_a_computed_answer(store, cache, tenant, kb_id):
    """只交两期原文 = 没回答问题；给出重算后的差值才放行。"""
    facts = await _ask(store, cache, tenant, kb_id, GROWTH_QUESTION, TWO_FACTS)
    assert facts.status == "abstain"
    assert facts.failure_type == "incomplete_answer"
    assert facts.answer is None
    assert "没有给出派生结论" in (facts.reason or "")
    # 证据仍然返回：用户能看到「差在哪」，而不是黑箱拒答
    assert facts.evidence

    computed = await _ask(store, cache, tenant, kb_id, GROWTH_QUESTION, DELTA_OK)
    assert computed.status == "success"
    assert "[S1]" in (computed.answer or "")
    assert "10" in (computed.answer or "") and "万元" in (computed.answer or "")


LEAVE_QUESTION = "年假可以结转到下一年吗？"

LEAVE_DOC = """# 员工手册

## 年假

入职满一年享有 5 天年假。
年假当年有效，不结转至下一年。
"""

# 第二例误答：断言有引用支撑、数值也对，但答的是「有几天」，用户问的是「能不能结转」。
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


async def test_yes_no_request_needs_a_judgement(store, cache, tenant, kb_id):
    """是非题要么给出判定，要么明说文档没规定；只陈述相邻条款算没答。"""
    facts = await _ask(
        store, cache, tenant, kb_id, LEAVE_QUESTION, LEAVE_WRONG_FACTS, document=LEAVE_DOC
    )
    assert facts.status == "abstain"
    assert facts.failure_type == "incomplete_answer"
    assert facts.answer is None
    assert "判定" in (facts.reason or "")
    assert facts.evidence

    judgement = await _ask(
        store, cache, tenant, kb_id, LEAVE_QUESTION, LEAVE_CORRECT, document=LEAVE_DOC
    )
    assert judgement.status == "success"
    assert "不能结转" in (judgement.answer or "")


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


async def test_unspecified_answer_needs_a_silent_document(store, cache, tenant, kb_id):
    """文档没写就必须说「没写」；文档写了还这样说，必须拦住。"""
    silent = await _ask(
        store, cache, tenant, kb_id, LEAVE_QUESTION, SILENT_ANSWER, document=SILENT_DOC
    )
    assert silent.status == "success"
    assert "未明确规定" in (silent.answer or "")
    assert silent.citations

    # 换一份知识库：同一份文档不能既「没规定」又「有规定」
    explicit_kb = await store.create_knowledge_base(tenant.context, unique("kb"))
    explicit = await _ask(
        store,
        cache,
        tenant,
        explicit_kb,
        LEAVE_QUESTION,
        SILENT_ANSWER,
        document=EXPLICIT_DOC,
    )
    assert explicit.status == "abstain"
    assert explicit.failure_type == "incomplete_answer"
    assert explicit.answer is None
