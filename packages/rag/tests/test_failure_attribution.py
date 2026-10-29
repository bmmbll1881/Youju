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
