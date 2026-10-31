from evidence_reflective_rag.schemas import (
    EvidenceSet,
    RetrievalHit,
    SourceLocation,
    VerificationIssueType,
    VerificationStatus,
)
from evidence_reflective_rag.verifier import VerificationService

Q3_TEXT = "2025 年第三季度营收为 100 万元。"
Q1_TEXT = "2026 年第一季度营收为 120 万元。"


def _hit(chunk_id, text, dense_score, rank):
    return RetrievalHit(
        chunk_id=chunk_id,
        text=text,
        contextual_text="Document: report.txt | Section: revenue",
        source=SourceLocation(document_id="doc_1", start=0, end=len(text), section="revenue"),
        dense_score=dense_score,
        rank=rank,
    )


def _evidence_set():
    hits = [
        _hit("chk_1", Q3_TEXT, 0.9, 1),
        _hit("chk_2", Q1_TEXT, 0.6, 2),
    ]
    return EvidenceSet(index_version_id="idx_1", selected_chunk_ids=["chk_1", "chk_2"], hits=hits)


def _verify(answer):
    return VerificationService().verify(answer, _evidence_set())


def test_invalid_citation_id_is_reported():
    report = _verify(f"{Q3_TEXT}[S99]")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.INVALID_CITATION
    )
    assert issue.citation_ids == ["S99"]
    assert "outside the current evidence set" in issue.reason


def test_malformed_citation_format_is_reported():
    report = _verify(f"{Q3_TEXT}[3]")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.INVALID_CITATION
    )
    assert issue.citation_ids == ["3"]
    assert "not a valid [Sx]" in issue.reason


def test_claim_without_citation_is_unsupported():
    report = _verify("公司经营表现良好。")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.UNSUPPORTED_CLAIM
    )
    assert "no citation" in issue.reason


def test_claim_cited_but_not_supported_is_unsupported():
    report = _verify("公司经营表现良好。[S1]")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.UNSUPPORTED_CLAIM
    )
    assert issue.citation_ids == ["S1"]
    assert issue.chunk_ids == ["chk_1"]
    assert "not supported" in issue.reason


def test_numeric_mismatch_is_reported():
    report = _verify("2025 年第三季度营收为 120 万元。[S1]")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.NUMERIC_MISMATCH
    )
    assert issue.citation_ids == ["S1"]
    assert issue.chunk_ids == ["chk_1"]
    assert "120万" in issue.reason
    assert all(i.issue_type is not VerificationIssueType.TEMPORAL_MISMATCH for i in report.issues)


def test_temporal_mismatch_is_reported():
    report = _verify("2026 年第一季度营收为 100 万元。[S1]")
    assert report.status is VerificationStatus.FAIL
    issue = next(
        issue
        for issue in report.issues
        if issue.issue_type is VerificationIssueType.TEMPORAL_MISMATCH
    )
    assert "2026" in issue.reason
    assert "第一季度" in issue.reason
    assert all(i.issue_type is not VerificationIssueType.NUMERIC_MISMATCH for i in report.issues)


def test_valid_answer_passes_with_verified_citations():
    answer = f"{Q3_TEXT}[S1]\n{Q1_TEXT}[S2]"
    report = _verify(answer)
    assert report.status is VerificationStatus.PASS
    assert report.issues == []
    assert len(report.claims) == 2
    assert report.claims[0].citation_ids == ["S1"]
    assert report.claims[1].citation_ids == ["S2"]
    assert report.verified_citation_ids == ["S1", "S2"]


def test_insufficient_evidence_sentence_is_exempt():
    report = _verify("证据不足。")
    assert report.status is VerificationStatus.PASS
    assert report.claims == []
    assert report.issues == []


def test_report_is_serializable_and_created_at_is_set():
    report = _verify(f"{Q3_TEXT}[S1]")
    payload = report.model_dump(mode="json")
    assert payload["status"] == "pass"
    assert payload["created_at"]


def test_number_attached_to_the_wrong_attribute_fails_verification():
    """两个数字都在同一引用片段里，但配错了属性——旧实现（子串存在性）必然漏过。

    证据：2025 年第三季度营收为 100 万元，成本为 60 万元。
    答案：2025 年第三季度营收为 60 万元。 [S1]     <- 数字都在证据里，但是错的
    """
    text = "2025 年第三季度营收为 100 万元，成本为 60 万元。"
    evidence = EvidenceSet(
        index_version_id="idx_1",
        selected_chunk_ids=["chk_1"],
        hits=[_hit("chk_1", text, 0.9, 1)],
    )

    report = VerificationService().verify("2025 年第三季度营收为 60 万元。 [S1]", evidence)

    assert report.status is VerificationStatus.FAIL
    issue = next(
        item for item in report.issues if item.issue_type is VerificationIssueType.NUMERIC_MISMATCH
    )
    assert "营收" in issue.reason
    assert "100万" in issue.reason
    assert "60万" in issue.reason


def test_correct_numbers_still_pass_after_fact_check():
    text = "2025 年第三季度营收为 100 万元，成本为 60 万元。"
    evidence = EvidenceSet(
        index_version_id="idx_1",
        selected_chunk_ids=["chk_1"],
        hits=[_hit("chk_1", text, 0.9, 1)],
    )

    report = VerificationService().verify("2025 年第三季度营收为 100 万元。 [S1]", evidence)

    assert report.status is VerificationStatus.PASS


def test_wrong_chinese_numeral_is_caught():
    """中文数字（三年 / 五年）以前完全不在检查范围内。"""
    text = "保密义务在合同终止后继续有效三年。"
    evidence = EvidenceSet(
        index_version_id="idx_1",
        selected_chunk_ids=["chk_1"],
        hits=[_hit("chk_1", text, 0.9, 1)],
    )

    report = VerificationService().verify("保密义务在合同终止后继续有效五年。 [S1]", evidence)

    assert report.status is VerificationStatus.FAIL
    assert any(
        issue.issue_type is VerificationIssueType.NUMERIC_MISMATCH for issue in report.issues
    )


# ---------------------------------------------------------------- 派生结论（区间比较）
DELTA_EVIDENCE_TEXT = "2025年第三季度营业收入为100万元。2025年第二季度营业收入为90万元。"


def _delta_evidence():
    hits = [_hit("chk_d", DELTA_EVIDENCE_TEXT, 0.9, 1)]
    return EvidenceSet(index_version_id="idx_d", selected_chunk_ids=["chk_d"], hits=hits)


def _verify_delta(answer, derived):
    return VerificationService().verify(answer, _delta_evidence(), derived=derived)


def test_derived_delta_line_passes_when_it_recomputes():
    """差值与百分比不在原文里：从引用片段重算对得上就通过。"""
    line = "第三季度营业收入较第二季度增长10万元，增幅11.11%。"
    answer = (
        "2025年第三季度营业收入为100万元。 [S1]\n"
        "2025年第二季度营业收入为90万元。 [S1]\n"
        f"{line} [S1]"
    )
    report = _verify_delta(answer, [line])
    assert report.status is VerificationStatus.PASS, [issue.reason for issue in report.issues]


def test_derived_delta_line_fails_when_the_numbers_do_not_recompute():
    """生成端算错、或有人改了答案里的数：重算对不上必须判失败。"""
    wrong = "第三季度营业收入较第二季度增长30万元，增幅33.33%。"
    answer = (
        "2025年第三季度营业收入为100万元。 [S1]\n"
        "2025年第二季度营业收入为90万元。 [S1]\n"
        f"{wrong} [S1]"
    )
    report = _verify_delta(answer, [wrong])
    assert report.status is VerificationStatus.FAIL
    assert any(
        issue.issue_type is VerificationIssueType.NUMERIC_MISMATCH for issue in report.issues
    )


def test_derived_line_is_not_checked_by_plain_numeric_matching():
    """派生行必须走重算，而不是"数字必须在引用里逐字出现"——
    后者会把正确的差值判成错误（证据里根本没有 10 万这个数）。"""
    line = "第三季度营业收入较第二季度增长10万元，增幅11.11%。"
    answer = f"{line} [S1]"
    report = _verify_delta(answer, [line])
    assert report.status is VerificationStatus.PASS
