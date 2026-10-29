"""不依赖外部评估模型的项目自定义指标。"""

from collections.abc import Iterable
from typing import Any


def citation_valid(record: dict[str, Any]) -> bool | None:
    verification = record.get("verification", {})
    if not verification:
        return None
    return not any(
        issue.get("issue_type") == "invalid_citation" for issue in verification.get("issues", [])
    )


def verification_passed(record: dict[str, Any]) -> bool | None:
    status = record.get("verification", {}).get("status")
    return None if status is None else status == "pass"


def unsupported_claim_count(record: dict[str, Any]) -> int:
    return sum(
        issue.get("issue_type") == "unsupported_claim"
        for issue in record.get("verification", {}).get("issues", [])
    )


def route_correct(record: dict[str, Any]) -> bool | None:
    expected = record.get("expected_route")
    return None if expected is None else record.get("route") == expected


def retrieval_recall(record: dict[str, Any]) -> float | None:
    relevant = set(record.get("relevant_chunk_ids", []))
    if not relevant:
        return None
    retrieved = set(record.get("retrieved_chunk_ids", []))
    return len(relevant & retrieved) / len(relevant)


def correct_abstention(record: dict[str, Any]) -> bool | None:
    expected = record.get("expected_route")
    if expected not in {"abstain", "clarify"}:
        return None
    return record.get("route") == expected


def _mean(values: Iterable[float | bool | None]) -> float | None:
    usable = [float(value) for value in values if value is not None]
    return sum(usable) / len(usable) if usable else None


def summarize_custom_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总自定义指标，并保留无答案样本的分母语义。"""
    citation_values = [citation_valid(record) for record in records]
    verification_values = [verification_passed(record) for record in records]
    route_values = [route_correct(record) for record in records]
    abstention_values = [correct_abstention(record) for record in records]
    recall_values = [retrieval_recall(record) for record in records]
    return {
        "sample_count": len(records),
        "citation_valid_rate": _mean(citation_values),
        "verification_pass_rate": _mean(verification_values),
        "route_accuracy": _mean(route_values),
        "correct_abstention_rate": _mean(abstention_values),
        "retrieval_recall": _mean(recall_values),
        "retrieval_recall_sample_count": sum(value is not None for value in recall_values),
        "unsupported_claim_count": sum(unsupported_claim_count(record) for record in records),
        "average_retrieval_rounds": _mean(record.get("retrieval_rounds", 0) for record in records),
    }


def custom_metrics_for_record(record: dict[str, Any]) -> dict[str, Any]:
    """返回单条样本的项目自定义指标。"""
    return {
        "citation_valid": citation_valid(record),
        "verification_passed": verification_passed(record),
        "unsupported_claim_count": unsupported_claim_count(record),
        "route_correct": route_correct(record),
        "correct_abstention": correct_abstention(record),
        "retrieval_recall": retrieval_recall(record),
        "retrieval_rounds": record.get("retrieval_rounds", 0),
    }
