"""单元测试：评测指标聚合与回归门禁（含「故意劣化必须变红」）。"""

from __future__ import annotations

import pytest

from tests.eval.metrics import (
    METRIC_NAMES,
    compute_metrics,
    enforce,
    ndcg_at,
)

pytestmark = pytest.mark.unit

BASELINE_METRICS = {
    "recall_at_5": 0.90,
    "ndcg_at_5": 0.75,
    "lexical_hit_rate": 0.90,
    "faithfulness": 1.00,
    "citation_support_rate": 1.00,
    "hallucination_rate": 0.00,
    "abstention_precision": 1.00,
}
BASELINE = {
    "version": 2,
    "case_count": 80,
    "kb_count": 4,
    "metrics": BASELINE_METRICS,
}


def _answer_case(*, rank=1, lexical=True, faithful=True, support=True, hallucinated=False):
    return {
        "kind": "answer",
        "hit_rank": rank,
        "hit_by_lexical": lexical,
        "faithful": faithful,
        "citation_support": support,
        "hallucinated": hallucinated,
    }


def test_ndcg_discounts_by_rank():
    assert ndcg_at(None) == 0.0
    assert ndcg_at(0) == 0.0
    assert ndcg_at(1) == 1.0
    assert 0 < ndcg_at(3) < ndcg_at(1)


def test_compute_metrics_aggregates_all_directions():
    records = [
        _answer_case(),
        _answer_case(rank=None, lexical=False, faithful=False, support=False, hallucinated=True),
        {"kind": "abstain", "abstained": True},
        {"kind": "abstain", "abstained": False},
    ]
    metrics = compute_metrics(records)
    assert set(metrics) == set(METRIC_NAMES)
    assert metrics["recall_at_5"] == 0.5
    assert metrics["ndcg_at_5"] == 0.5
    assert metrics["lexical_hit_rate"] == 0.5
    assert metrics["faithfulness"] == 0.5
    assert metrics["citation_support_rate"] == 0.5
    assert metrics["hallucination_rate"] == 0.5
    assert metrics["abstention_precision"] == 0.5


def test_compute_metrics_on_empty_records_is_zero_not_error():
    metrics = compute_metrics([])
    assert all(value == 0.0 for value in metrics.values())


def test_enforce_passes_when_metrics_meet_baseline():
    assert enforce(BASELINE_METRICS, BASELINE, case_count=80, kb_count=4) == []
    slightly_better = {**BASELINE_METRICS, "recall_at_5": 0.95}
    assert enforce(slightly_better, BASELINE, case_count=82, kb_count=5) == []


@pytest.mark.parametrize(
    ("name", "delta"),
    [
        ("recall_at_5", -0.20),
        ("ndcg_at_5", -0.10),
        ("lexical_hit_rate", -0.30),
        ("faithfulness", -0.20),
        ("citation_support_rate", -0.5),
        ("hallucination_rate", +0.25),
        ("abstention_precision", -0.5),
    ],
)
def test_enforce_catches_each_degraded_metric(name: str, delta: float):
    degraded = {**BASELINE_METRICS, name: round(BASELINE_METRICS[name] + delta, 4)}
    problems = enforce(degraded, BASELINE, case_count=80, kb_count=4)
    assert len(problems) == 1
    assert name in problems[0]


def test_enforce_tolerance_allows_float_noise():
    noisy = {**BASELINE_METRICS, "recall_at_5": 0.897}
    assert enforce(noisy, BASELINE, case_count=80, kb_count=4, tolerance=0.005) == []


def test_enforce_blocks_shrinking_the_suite():
    problems = enforce(BASELINE_METRICS, BASELINE, case_count=40, kb_count=4)
    assert any("用例数" in problem for problem in problems)
    problems = enforce(BASELINE_METRICS, BASELINE, case_count=80, kb_count=2)
    assert any("知识库数" in problem for problem in problems)


def test_enforce_blocks_missing_metrics():
    incomplete = {key: value for key, value in BASELINE_METRICS.items() if key != "ndcg_at_5"}
    problems = enforce(incomplete, BASELINE, case_count=80, kb_count=4)
    assert any("ndcg_at_5 缺失" in problem for problem in problems)


def test_intentional_degradation_makes_gate_red():
    """验收要求：故意劣化检索后门禁必须阻断发布，不能只打印一张表。"""
    degraded = {
        "recall_at_5": 0.35,
        "ndcg_at_5": 0.22,
        "lexical_hit_rate": 0.0,
        "faithfulness": 0.10,
        "citation_support_rate": 0.40,
        "hallucination_rate": 0.30,
        "abstention_precision": 0.55,
    }
    problems = enforce(degraded, BASELINE, case_count=80, kb_count=4)
    assert len(problems) == len(METRIC_NAMES)
