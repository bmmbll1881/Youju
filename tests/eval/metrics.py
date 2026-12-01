"""评测指标与回归门禁：纯函数，不依赖数据库或模型。

指标口径（见 README.md「验收与复现」）：

* ``recall_at_5`` / ``ndcg_at_5``：取值题的 gold 片段是否落在 Top-5 及其位次；
* ``lexical_hit_rate``：命中的 gold 片段里，有多少是词法（BM25）通道真的贡献过的
  ——只涨 dense 不涨词法，说明倒排那条路是摆设；
* ``faithfulness``：**独立复核**答案的每一行是否被它引用的片段支撑（引用可解析、
  数字在原文、属性与数字对得上）。这是 Ragas ``faithfulness`` 的确定性口径，
  不依赖裁判模型，因此能进 CI；
* ``citation_support_rate``：答案的每个引用都能在证据集中解析；
* ``hallucination_rate``：答案里出现证据之外数字的比例（越低越好）；
* ``abstention_precision``：库外问题被正确拒答的比例。

门禁除了比较指标，还会检查 **用例数与知识库数不得减少**——防止靠删用例刷指标。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HIGHER_IS_BETTER = (
    "recall_at_5",
    "ndcg_at_5",
    "lexical_hit_rate",
    "faithfulness",
    "citation_support_rate",
    "abstention_precision",
)
LOWER_IS_BETTER = ("hallucination_rate",)
METRIC_NAMES = HIGHER_IS_BETTER + LOWER_IS_BETTER
DEFAULT_TOLERANCE = 0.005
BASELINE_PATH = Path(__file__).with_name("baseline.json")


def ndcg_at(rank: int | None) -> float:
    """单个 gold 片段的 nDCG：命中第 rank 位（从 1 开始），未命中为 0。"""
    if rank is None or rank < 1:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def compute_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """从逐用例记录聚合指标；空记录返回全 0 而不是抛错，由门禁负责判失败。"""
    answer_cases = [record for record in records if record.get("kind") == "answer"]
    abstain_cases = [record for record in records if record.get("kind") == "abstain"]
    hits = [record.get("hit_rank") for record in answer_cases]
    total = len(answer_cases)
    recall = sum(1 for rank in hits if rank is not None) / total if total else 0.0
    ndcg = sum(ndcg_at(rank) for rank in hits) / total if total else 0.0
    lexical = (
        sum(1 for record in answer_cases if record.get("hit_by_lexical")) / total if total else 0.0
    )
    faithful = sum(1 for record in answer_cases if record.get("faithful")) / total if total else 0.0
    supported = (
        sum(1 for record in answer_cases if record.get("citation_support")) / total
        if total
        else 0.0
    )
    hallucinated = (
        sum(1 for record in answer_cases if record.get("hallucinated")) / total if total else 0.0
    )
    correct_abstain = (
        sum(1 for record in abstain_cases if record.get("abstained")) / len(abstain_cases)
        if abstain_cases
        else 0.0
    )
    return {
        "recall_at_5": round(recall, 6),
        "ndcg_at_5": round(ndcg, 6),
        "lexical_hit_rate": round(lexical, 6),
        "faithfulness": round(faithful, 6),
        "citation_support_rate": round(supported, 6),
        "hallucination_rate": round(hallucinated, 6),
        "abstention_precision": round(correct_abstain, 6),
    }


def enforce(
    metrics: Mapping[str, float],
    baseline: Mapping[str, Any],
    *,
    case_count: int,
    kb_count: int,
    tolerance: float = DEFAULT_TOLERANCE,
) -> list[str]:
    """返回全部违规项；空列表表示门禁通过。"""
    problems: list[str] = []
    expected_cases = int(baseline.get("case_count", 0))
    expected_kbs = int(baseline.get("kb_count", 0))
    if case_count < expected_cases:
        problems.append(f"用例数从 {expected_cases} 降到 {case_count}，禁止靠删用例刷指标")
    if kb_count < expected_kbs:
        problems.append(f"知识库数从 {expected_kbs} 降到 {kb_count}")

    baseline_metrics = baseline.get("metrics", {})
    for name in METRIC_NAMES:
        if name not in metrics or name not in baseline_metrics:
            problems.append(f"指标 {name} 缺失（结果或基线）")
            continue
        current = float(metrics[name])
        expected = float(baseline_metrics[name])
        if name in LOWER_IS_BETTER:
            if current > expected + tolerance:
                problems.append(f"{name} 恶化：{current:.4f} > {expected:.4f} + {tolerance}")
        elif current < expected - tolerance:
            problems.append(f"{name} 退化：{current:.4f} < {expected:.4f} - {tolerance}")
    return problems


def load_baseline(path: Path = BASELINE_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_baseline(
    metrics: Mapping[str, float],
    *,
    case_count: int,
    kb_count: int,
    path: Path = BASELINE_PATH,
) -> None:
    payload = {
        "version": 2,
        "case_count": case_count,
        "kb_count": kb_count,
        "tolerance": DEFAULT_TOLERANCE,
        "direction": {
            **{name: "higher" for name in HIGHER_IS_BETTER},
            **{name: "lower" for name in LOWER_IS_BETTER},
        },
        "metrics": {name: round(float(value), 6) for name, value in metrics.items()},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
