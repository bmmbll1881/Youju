"""单元测试：5 类真实迁移漂移的正向回归与反向变异（Mutation）检测。"""

from __future__ import annotations

import pytest

from tests.eval.drift_mutations import DRIFT_CASES, run_drift_mutation_suite

pytestmark = pytest.mark.unit


def test_drift_mutation_suite_passes_all_five_classes():
    summary = run_drift_mutation_suite()
    assert summary["case_count"] == 5
    assert summary["regression_passed"] == 5
    assert summary["mutations_caught"] == 5
    assert summary["gate_ok"] is True


@pytest.mark.parametrize("case", DRIFT_CASES, ids=lambda item: item.id)
def test_each_drift_case_catches_its_injected_mutation(case):
    assert case.check() is True, f"{case.id} 正向回归失败"
    with case.mutate():
        assert case.check() is False, f"{case.id} 注入退化变异后未被门禁检出"
