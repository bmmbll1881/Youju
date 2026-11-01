from collections.abc import Iterable
from dataclasses import dataclass

from .ids import new_id, utc_now
from .schemas import (
    EvidenceDecision,
    EvidenceDecisionType,
    FailureReport,
    FailureType,
    RetrievalResult,
    VerificationIssue,
    VerificationIssueType,
    VerificationReport,
    VerificationStatus,
)

# 失败类型
_ROOT_CAUSE_BY_TYPE: dict[FailureType, str] = {
    FailureType.AMBIGUOUS_QUESTION: (
        "the question is under-specified and the decision layer requested "
        "clarification before answering"
    ),
    FailureType.EVIDENCE_ABSENT: (
        "retrieval returned no chunks, so there is nothing to ground an answer on"
    ),
    FailureType.INSUFFICIENT_COVERAGE: (
        "retrieval returned chunks but the decision layer reported missing facts"
    ),
    FailureType.RETRIEVAL_MISS: (
        "the pipeline abstained without a specific signal; likely the retrieved "
        "chunks did not match the question intent"
    ),
    FailureType.CITATION_MISMATCH: (
        "the answer contained citations that are malformed, out of range, or "
        "inconsistent with the cited chunks"
    ),
    FailureType.UNSUPPORTED_CLAIM: (
        "the answer contained factual claims not supported by their cited chunks"
    ),
    FailureType.NUMERIC_MISMATCH: (
        "a number (with unit) in the answer does not appear in the cited chunks"
    ),
    FailureType.TEMPORAL_MISMATCH: (
        "a year or quarter in the answer does not appear in the cited chunks"
    ),
}

# 失败类型对应的策略
_STRATEGY_BY_TYPE: dict[FailureType, str | None] = {
    FailureType.AMBIGUOUS_QUESTION: "ask_clarifying_question",
    FailureType.EVIDENCE_ABSENT: "broaden_query_or_expand_corpus",
    FailureType.INSUFFICIENT_COVERAGE: "add_targeted_retrieval",
    FailureType.RETRIEVAL_MISS: "rewrite_query_and_retry",
    FailureType.CITATION_MISMATCH: "regenerate_with_strict_citations",
    FailureType.UNSUPPORTED_CLAIM: "regenerate_with_evidence_grounding",
    FailureType.NUMERIC_MISMATCH: "regenerate_with_verbatim_numbers",
    FailureType.TEMPORAL_MISMATCH: "regenerate_with_verbatim_time_refs",
}

# 失败类型对应的置信度
_CONFIDENCE_BY_TYPE: dict[FailureType, float] = {
    FailureType.AMBIGUOUS_QUESTION: 0.95,
    FailureType.EVIDENCE_ABSENT: 0.95,
    FailureType.INSUFFICIENT_COVERAGE: 0.80,
    FailureType.CITATION_MISMATCH: 0.85,
    FailureType.UNSUPPORTED_CLAIM: 0.70,
    FailureType.NUMERIC_MISMATCH: 0.85,
    FailureType.TEMPORAL_MISMATCH: 0.85,
    FailureType.RETRIEVAL_MISS: 0.40,
}


# 失败 Attribution
@dataclass(frozen=True)
class Attribution:
    failure_type: FailureType
    evidence_chunk_ids: list[str]
    verifier_issue_ids: list[str]


class FailureAttributor:
    @staticmethod
    def _classify_abstention(
        retrieval_result: RetrievalResult,
        evidence_decision: EvidenceDecision,
    ) -> Attribution:
        """根据检索结果和证据决策分类 abstention"""
        if evidence_decision.decision is EvidenceDecisionType.CLARIFY:
            # 问题本身有歧义，与hits无关
            return Attribution(FailureType.AMBIGUOUS_QUESTION, [], [])

        if not retrieval_result.hits:
            # 检索结果为空，物理上不存在 hits
            return Attribution(FailureType.EVIDENCE_ABSENT, [], [])

        if evidence_decision.missing_facts:
            return Attribution(
                FailureType.INSUFFICIENT_COVERAGE,
                [hit.chunk_id for hit in retrieval_result.hits],
                [],
            )

        return Attribution(
            FailureType.RETRIEVAL_MISS,
            [hit.chunk_id for hit in retrieval_result.hits],
            [],
        )

    def _classify_verifier_failure(
        self,
        verification_report: VerificationReport,
    ) -> Attribution:
        """根据验证报告分类 verifier失败"""
        issues: list[VerificationIssue] = list(verification_report.issues)
        issue_types = {issue.issue_type for issue in issues}

        if VerificationIssueType.INVALID_CITATION in issue_types:
            failure_type = FailureType.CITATION_MISMATCH
        elif VerificationIssueType.NUMERIC_MISMATCH in issue_types:
            failure_type = FailureType.NUMERIC_MISMATCH
        elif VerificationIssueType.TEMPORAL_MISMATCH in issue_types:
            failure_type = FailureType.TEMPORAL_MISMATCH
        else:
            failure_type = FailureType.UNSUPPORTED_CLAIM

        return Attribution(
            failure_type=failure_type,
            evidence_chunk_ids=self._collect_chunk_ids(issues),
            verifier_issue_ids=self._collect_issue_ids(issues),
        )

    @staticmethod
    def _collect_chunk_ids(issues: Iterable[VerificationIssue]) -> list[str]:
        """收集证据块 ID"""
        seen: set[str] = set()
        ordered: list[str] = []
        for issue in issues:
            for chunk_id in getattr(issue, "chunk_ids", None) or ():
                if chunk_id not in seen:
                    seen.add(chunk_id)
                    ordered.append(chunk_id)
        return ordered

    @staticmethod
    def _collect_issue_ids(issues: Iterable[VerificationIssue]) -> list[str]:
        """收集验证问题 ID"""
        seen: set[str] = set()
        ordered: list[str] = []
        for issue in issues:
            issue_id = getattr(issue, "id", None)
            if issue_id and issue_id not in seen:
                seen.add(issue_id)
                ordered.append(issue_id)
        return ordered

    @staticmethod
    def _build(
        run_id: str,
        attribution: Attribution,
        detail: str | None = None,
    ) -> FailureReport:
        """根据 Attribution 创建 FailureReport

        ``detail`` 是**这一次**的具体原因（门控判断或校验问题原文）。
        ``root_cause`` 保持按类型写死的通用表述——两者分工不同：
        前者告诉调用方「到底缺什么」，后者用于聚合统计。
        """
        failure_type = attribution.failure_type
        return FailureReport(
            id=new_id("failure_"),
            run_id=run_id,
            failure_type=failure_type,
            root_cause=_ROOT_CAUSE_BY_TYPE[failure_type],
            detail=detail or None,
            evidence_chunk_ids=attribution.evidence_chunk_ids,
            verifier_issue_ids=attribution.verifier_issue_ids,
            suggested_strategy=_STRATEGY_BY_TYPE.get(failure_type),
            confidence=_CONFIDENCE_BY_TYPE[failure_type],
            created_at=utc_now(),
        )

    def attribute_abstention(
        self,
        run_id: str,
        retrieval_result: RetrievalResult,
        evidence_decision: EvidenceDecision,
    ) -> FailureReport:
        """根据检索结果和证据决策分类 abstention"""
        if evidence_decision.decision is EvidenceDecisionType.ANSWER:
            raise ValueError(
                "attribute_abstention called with an ANSWER decision; "
                "use attribute_verifier_failure for verification failures"
            )
        return self._build(
            run_id,
            self._classify_abstention(retrieval_result, evidence_decision),
            detail=evidence_decision.reason or None,
        )

    def attribute_verifier_failure(
        self,
        run_id: str,
        verification_report: VerificationReport,
    ) -> FailureReport:
        """根据验证报告分类 verifier 失败"""
        if verification_report.status is not VerificationStatus.FAIL:
            raise ValueError("attribute_verifier_failure requires a FAIL verification report")
        issues = list(verification_report.issues)
        return self._build(
            run_id=run_id,
            attribution=self._classify_verifier_failure(verification_report),
            # 第一条问题原文就是最具体的原因（重算不过、引用越界……）
            detail=issues[0].reason if issues else None,
        )
