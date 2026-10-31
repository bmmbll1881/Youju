from datetime import UTC, datetime

import pytest

from evidence_reflective_rag.failure_attribution import FailureAttributor
from evidence_reflective_rag.schemas import (
    EvidenceDecision,
    EvidenceDecisionType,
    FailureType,
    RetrievalResult,
    VerificationIssue,
    VerificationIssueType,
    VerificationReport,
    VerificationStatus,
)


def _report(issue_types):
    issues = [
        VerificationIssue(
            issue_type=issue_type,
            chunk_ids=["chunk_1"],
        )
        for issue_type in issue_types
    ]
    return VerificationReport(
        status=VerificationStatus.FAIL,
        issues=issues,
        created_at=datetime.now(UTC),
    )


def _hit(chunk_id: str):
    from evidence_reflective_rag.schemas import RetrievalHit, SourceLocation

    return RetrievalHit(
        chunk_id=chunk_id,
        text="2025年第三季度毛利率为35%。",
        contextual_text="doc",
        source=SourceLocation(document_id="d", start=0, end=10, section=None),
        dense_score=0.5,
        rank=1,
    )


def test_empty_retrieval_is_classified_as_evidence_absent():
    report = FailureAttributor().attribute_abstention(
        "run_1",
        RetrievalResult(query="q"),
        EvidenceDecision(
            decision=EvidenceDecisionType.RETRY,
            reason="no hits",
        ),
    )
    assert report.failure_type is FailureType.EVIDENCE_ABSENT
    assert report.evidence_chunk_ids == []
    assert report.run_id == "run_1"
    assert report.id.startswith("failure_")


def test_clarification_takes_priority_over_missing_hits():
    report = FailureAttributor().attribute_abstention(
        "run_1",
        RetrievalResult(query="q"),
        EvidenceDecision(
            decision=EvidenceDecisionType.CLARIFY,
            reason="ambiguous",
        ),
    )
    assert report.failure_type is FailureType.AMBIGUOUS_QUESTION


@pytest.mark.parametrize(
    ("issue_type", "failure_type"),
    [
        (VerificationIssueType.INVALID_CITATION, FailureType.CITATION_MISMATCH),
        (VerificationIssueType.NUMERIC_MISMATCH, FailureType.NUMERIC_MISMATCH),
        (VerificationIssueType.TEMPORAL_MISMATCH, FailureType.TEMPORAL_MISMATCH),
        (VerificationIssueType.UNSUPPORTED_CLAIM, FailureType.UNSUPPORTED_CLAIM),
    ],
)
def test_verifier_issue_types_are_classified(issue_type, failure_type):
    report = FailureAttributor().attribute_verifier_failure(
        "run_1",
        _report([issue_type]),
    )
    assert report.failure_type is failure_type
    assert report.evidence_chunk_ids == ["chunk_1"]
    assert len(report.verifier_issue_ids) == 1


def test_verifier_failure_requires_failed_report():
    report = _report([])
    report.status = VerificationStatus.PASS
    with pytest.raises(ValueError, match="FAIL verification report"):
        FailureAttributor().attribute_verifier_failure("run_1", report)


def test_abstention_report_carries_the_concrete_reason():
    """报告要带上**这一次**的具体原因，而不是只有按类型写死的通用文案。

    门控/两跳/区间比较已经把原因算清楚了（"缺第三季度的研发费用"），
    在这里被压成固定文案，调用方就只能说"证据不足"。
    """
    report = FailureAttributor().attribute_abstention(
        "run_1",
        RetrievalResult(query="q", hits=[_hit("chunk_1")]),
        EvidenceDecision(
            decision=EvidenceDecisionType.RETRY,
            reason="no evidence for 研发费用 on 第三季度",
            missing_facts=["no evidence for 研发费用 on 第三季度"],
        ),
    )

    assert report.detail == "no evidence for 研发费用 on 第三季度"
    # root_cause 保持通用表述：它用于聚合统计
    assert report.root_cause != report.detail


def test_verifier_failure_report_carries_the_first_issue_reason():
    """校验失败同理：第一条问题的原文就是最具体的原因。"""
    report = FailureAttributor().attribute_verifier_failure(
        "run_2",
        VerificationReport(
            status=VerificationStatus.FAIL,
            issues=[
                VerificationIssue(
                    issue_type=VerificationIssueType.NUMERIC_MISMATCH,
                    chunk_ids=["chunk_1"],
                    reason="derived delta 12万元 does not match the cited values",
                )
            ],
            created_at=datetime.now(UTC),
        ),
    )

    assert report.failure_type is FailureType.NUMERIC_MISMATCH
    assert report.detail == "derived delta 12万元 does not match the cited values"
