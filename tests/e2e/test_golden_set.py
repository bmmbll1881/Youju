"""E2E：多库 golden set 回归门禁 + 故意劣化必须变红。"""

from __future__ import annotations

import pytest

from tests.e2e.golden import build_golden
from tests.eval.gate import run_eval
from tests.eval.metrics import enforce, load_baseline

pytestmark = pytest.mark.e2e


async def test_golden_set_size_and_structure():
    golden = build_golden()
    assert len(golden["knowledge_bases"]) >= 4
    assert len(golden["cases"]) >= 60
    assert all(len(kb["documents"]) >= 2 for kb in golden["knowledge_bases"])
    assert {case["kind"] for case in golden["cases"]} == {"answer", "abstain"}
    assert len({case["id"] for case in golden["cases"]}) == len(golden["cases"])


async def test_golden_set_meets_regression_baseline():
    metrics, case_count, kb_count = await run_eval()
    baseline = load_baseline()
    problems = enforce(metrics, baseline, case_count=case_count, kb_count=kb_count)
    assert problems == [], "\n".join(problems)
    assert metrics["hallucination_rate"] == 0.0
    assert metrics["abstention_precision"] == 1.0


async def test_degraded_retrieval_is_blocked_by_gate():
    """真实链路劣化（查询换成无关扰动）后，门禁必须列出退化项。"""
    metrics, case_count, kb_count = await run_eval(degrade=True)
    baseline = load_baseline()
    problems = enforce(metrics, baseline, case_count=case_count, kb_count=kb_count)
    assert problems, "劣化后门禁仍然通过，回归保护失效"
    assert any("recall_at_5" in problem or "ndcg_at_5" in problem for problem in problems)
