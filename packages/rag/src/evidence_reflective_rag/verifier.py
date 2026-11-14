"""答案校验流水线：引用格式、断言覆盖、数值/时间一致性的确定性规则检查。

阈值收敛：``coverage_threshold`` 默认值来自 ``thresholds.py``（单一事实来源），
容器可按 ``Settings`` 注入，保留原默认值且行为不变（知识点：配置外置）。
"""

import re
from dataclasses import dataclass, field

from . import delta
from .factcheck import check_claim
from .ids import utc_now
from .schemas import (
    Claim,
    EvidenceSet,
    VerificationIssue,
    VerificationIssueType,
    VerificationReport,
    VerificationStatus,
)
from .textutil import bigrams
from .thresholds import VERIFIER_COVERAGE_THRESHOLD

# 中文句末标点，或后面跟空白/行尾的英文 .!?。
# 负向回顾用于避免在带点缩写内部错误切句，例如
# “U.S.” 或 “e.g.”。
_SENTENCE_BOUNDARY = re.compile(
    r"[。！？]"
    r"|(?<![A-Za-z]\.[A-Za-z])[.!?](?:\s+|$)"
)
_CITATION = re.compile(r"\[S(\d+)\]")
_BRACKET = re.compile(r"\[([^\]]*)\]")
_VALID_CITATION_BODY = re.compile(r"S\d+")
_QUARTER = re.compile(r"[Qq][1-4]|第[一二三四1234]季度")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
# 单位按长度从长到短排列，确保长单位优先匹配短单位。
_NUMBER_UNIT = re.compile(
    r"(\d+(?:\.\d+)?)"
    r"(万亿美元|亿美元|万亿元|亿元|万美元|万元|万亿|亿|万|美元|元|%|％)?"
)
_ERROR_SEVERITY = "error"


def _normalize(text: str) -> str:
    """移除空白和千分位分隔符，并统一全角百分号。

    用作包含关系比较的规范化形式。
    """
    return re.sub(r"[\s,，]+", "", text).replace("％", "%")


def _token_in_text(token: str, normalized_text: str) -> bool:
    """检查完整 token 是否包含在文本中。"""
    token = _normalize(token)
    if not token:
        return True
    prefix = r"(?<!\d)" if token[0].isdigit() else ""
    suffix = r"(?!\d)" if token[-1].isdigit() else ""
    return re.search(prefix + re.escape(token) + suffix, normalized_text) is not None


def _valid_citation_ids(evidence: EvidenceSet) -> set[str]:
    return {f"S{i}" for i in range(1, len(evidence.hits) + 1)}


def _split_sentences(answer: str) -> list[str]:
    """按换行和句末标点拆分文本。

    独立的 ``[Sx]`` 片段会合并回
    前一句，确保引用附着于对应断言。
    """
    sentences: list[str] = []
    for line in answer.splitlines():
        line = line.strip()
        if not line:
            continue
        start = 0
        for match in _SENTENCE_BOUNDARY.finditer(line):
            piece = line[start : match.end()].strip()
            if piece:
                sentences.append(piece)
            start = match.end()
        tail = line[start:].strip()
        if tail:
            sentences.append(tail)

    merged: list[str] = []
    for sentence in sentences:
        if merged and re.fullmatch(r"(?:\s*\[S\d+\])+", sentence):
            merged[-1] = f"{merged[-1]}{sentence}"
        else:
            merged.append(sentence)
    return merged


def _is_abstain(sentence: str) -> bool:
    """以“证据不足”结尾的句子属于非事实断言，免于校验。"""
    normalized = re.sub(r"[\s。！？.!?]+", "", sentence)
    return normalized.endswith("证据不足")


def _extract_tokens(normalized: str) -> tuple[list[str], list[str]]:
    """从规范化字符串中提取（时间 token、数值 token）。"""
    temporal = _YEAR.findall(normalized) + _QUARTER.findall(normalized)
    stripped = _QUARTER.sub(" ", _YEAR.sub(" ", normalized))
    numeric = [
        f"{match.group(1)}{match.group(2) or ''}" for match in _NUMBER_UNIT.finditer(stripped)
    ]
    return temporal, numeric


@dataclass
class ParsedClaim:
    """AnswerParser 的中间输出：一个句子级断言。"""

    raw: str
    text: str
    citation_ids: list[str] = field(default_factory=list)
    temporal_tokens: list[str] = field(default_factory=list)
    numeric_tokens: list[str] = field(default_factory=list)


class AnswerParser:
    """将答案拆分为断言，并提取 [Sx] 引用、年份、季度、数字及其单位。"""

    def parse(self, answer: str) -> list[ParsedClaim]:
        claims: list[ParsedClaim] = []
        for sentence in _split_sentences(answer):
            if _is_abstain(sentence):
                continue
            citation_ids = [f"S{value}" for value in _CITATION.findall(sentence)]
            text = _CITATION.sub("", sentence).strip()
            if not text:
                # 单独的“[S1]”片段没有可校验内容，跳过以避免污染报告。
                continue
            normalized = _normalize(text)
            temporal, numeric = _extract_tokens(normalized)
            claims.append(
                ParsedClaim(
                    raw=sentence,
                    text=text,
                    citation_ids=citation_ids,
                    temporal_tokens=temporal,
                    numeric_tokens=numeric,
                )
            )
        return claims


def _cited_hits(claim: ParsedClaim, evidence: EvidenceSet) -> list:
    """将断言中的引用 ID 解析为 evidence 中实际存在的检索命中项。"""
    hits = []
    for citation in claim.citation_ids:
        try:
            index = int(citation[1:]) - 1
        except ValueError:
            continue
        if 0 <= index < len(evidence.hits):
            hits.append(evidence.hits[index])
    return hits


class CitationFormatVerifier:
    """检查无引用事实断言、格式错误的方括号和未知引用 ID。"""

    def check(
        self,
        claims: list[ParsedClaim],
        evidence: EvidenceSet,
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        valid_ids = _valid_citation_ids(evidence)

        for claim in claims:
            malformed = [
                bracket.strip()
                for bracket in _BRACKET.findall(claim.raw)
                if not _VALID_CITATION_BODY.fullmatch(bracket.strip())
            ]
            for bracket in malformed:
                issues.append(
                    VerificationIssue(
                        issue_type=VerificationIssueType.INVALID_CITATION,
                        claim_text=claim.raw,
                        citation_ids=[bracket],
                        reason=f"citation [{bracket}] is not a valid [Sx] reference",
                    )
                )

            if not claim.citation_ids and not malformed:
                issues.append(
                    VerificationIssue(
                        issue_type=VerificationIssueType.UNSUPPORTED_CLAIM,
                        claim_text=claim.raw,
                        reason="factual claim has no citation",
                    )
                )

            for citation in claim.citation_ids:
                if citation not in valid_ids:
                    issues.append(
                        VerificationIssue(
                            issue_type=VerificationIssueType.INVALID_CITATION,
                            claim_text=claim.raw,
                            citation_ids=[citation],
                            reason=(f"citation [{citation}] is outside the current evidence set"),
                        )
                    )
        return issues


class ClaimCitationVerifier:
    """确定性规则检查，不是语义评审模型。
    要求断言与引用 Chunk 具有足够的 bigram 覆盖率，或至少一个时间/数值 token 原样出现在引用 Chunk 中。
    数字精确性由NumericConsistencyVerifier 处理。
    """

    def __init__(self, coverage_threshold: float = VERIFIER_COVERAGE_THRESHOLD):
        if not 0.0 <= coverage_threshold <= 1.0:
            raise ValueError("coverage_threshold must be within [0, 1]")
        self.coverage_threshold = coverage_threshold

    def check(
        self,
        claims: list[ParsedClaim],
        evidence: EvidenceSet,
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        # 缓存拼接后的 Chunk 二元组，避免多个断言引用相同命中项时重复扫描。
        bigram_cache: dict[str, set[str]] = {}

        def chunkbigrams(text: str) -> set[str]:
            cached = bigram_cache.get(text)
            if cached is None:
                cached = bigrams(text)
                bigram_cache[text] = cached
            return cached

        for claim in claims:
            if not claim.citation_ids:
                continue
            hits = _cited_hits(claim, evidence)
            if not hits:
                continue

            chunk_text = " ".join(hit.text for hit in hits)
            claim_bigrams = bigrams(claim.text)
            if not claim_bigrams:
                # 断言内容为空，没有可比较的内容。
                continue

            coverage = len(claim_bigrams & chunkbigrams(chunk_text)) / len(claim_bigrams)
            if coverage >= self.coverage_threshold:
                continue

            tokens = claim.temporal_tokens + claim.numeric_tokens
            normalized_chunk = _normalize(chunk_text)
            if tokens and any(_token_in_text(token, normalized_chunk) for token in tokens):
                continue

            issues.append(
                VerificationIssue(
                    issue_type=VerificationIssueType.UNSUPPORTED_CLAIM,
                    claim_text=claim.raw,
                    citation_ids=claim.citation_ids,
                    chunk_ids=[hit.chunk_id for hit in hits],
                    reason=(
                        f"claim is not supported by the cited chunks "
                        f"(bigram coverage {coverage:.2f})"
                    ),
                )
            )
        return issues


class NumericConsistencyVerifier:
    """事实级数字校验：不只查「值在不在证据里」，还查「值是否属于这个属性」。

    旧实现只做子串存在性检查，于是「张冠李戴」必然漏掉：

        证据：2025年第三季度毛利率为35%。2025年第三季度研发费用为8万元。
        答案：2025年第三季度毛利率为8万元。 [S1]      <- 判 PASS，实际是错的

    现在按「属性 ↔ 数值」绑定校验（见 :mod:`factcheck`）：
    先在引用片段里找含同一属性词的句子，再比对那句里的值；属性对不上或数值不同都报错。
    中文数字（三年 / 三十日）会先归一化，所以「五年」对不上「三年」也能被抓到。

    时间 token（年份、季度）仍单独校验——它们属于「时间约束」，不是事实数值。
    """

    def check(
        self,
        claims: list[ParsedClaim],
        evidence: EvidenceSet,
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        for claim in claims:
            if not claim.citation_ids:
                continue
            hits = _cited_hits(claim, evidence)
            if not hits:
                continue

            chunk_text = " ".join(hit.text for hit in hits)
            normalized_chunk = _normalize(chunk_text)
            chunk_ids = [hit.chunk_id for hit in hits]

            missing_temporal = [
                token
                for token in claim.temporal_tokens
                if not _token_in_text(token, normalized_chunk)
            ]
            if missing_temporal:
                issues.append(
                    VerificationIssue(
                        issue_type=VerificationIssueType.TEMPORAL_MISMATCH,
                        claim_text=claim.raw,
                        citation_ids=claim.citation_ids,
                        chunk_ids=chunk_ids,
                        reason=(
                            f"temporal mentions {missing_temporal} are not "
                            f"found in the cited chunks"
                        ),
                    )
                )

            for inconsistency in check_claim(claim.text, chunk_text):
                issues.append(
                    VerificationIssue(
                        issue_type=VerificationIssueType.NUMERIC_MISMATCH,
                        claim_text=claim.raw,
                        citation_ids=claim.citation_ids,
                        chunk_ids=chunk_ids,
                        reason=inconsistency.reason,
                    )
                )
        return issues


class DeltaClaimVerifier:
    """派生语气校验：差值与百分比不在原文里，只能**重算**。

    字面匹配对「算出来的数」天然失效：证据里只有 100 万与 90 万，"增长 10 万元、
    增幅 11.11%" 一个 token 都找不到。所以这类断言换一套判据：
    从被引用的片段里重新取两个值、重新算一遍，对不上就报错。

    只校验**生成阶段明确标记**的行（``VerificationService.verify(derived=...)``）——
    靠文本特征去猜「这行是不是算出来的」会把原文里的「较上年增长 10%」也误判成派生。
    """

    def check(self, claims: list[ParsedClaim], evidence: EvidenceSet) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        for claim in claims:
            hits = _cited_hits(claim, evidence)
            if not hits:
                continue
            chunk_text = " ".join(hit.text for hit in hits)
            for problem in delta.verify_line(claim.text, chunk_text):
                issues.append(
                    VerificationIssue(
                        issue_type=VerificationIssueType.NUMERIC_MISMATCH,
                        claim_text=claim.raw,
                        citation_ids=claim.citation_ids,
                        chunk_ids=[hit.chunk_id for hit in hits],
                        reason=problem,
                    )
                )
        return issues


class VerificationService:
    """四阶段验证流水线：

        AnswerParser -> CitationFormatVerifier -> ClaimCitationVerifier
        -> NumericConsistencyVerifier -> VerificationReport

    使用生成阶段的同一个 ``EvidenceSet`` 验证；引用文本已在 hits 中，
    因此无需重新检索。
    """

    def __init__(self, coverage_threshold: float = VERIFIER_COVERAGE_THRESHOLD):
        self.parser = AnswerParser()
        self.format_verifier = CitationFormatVerifier()
        self.claim_verifier = ClaimCitationVerifier(coverage_threshold)
        self.numeric_verifier = NumericConsistencyVerifier()
        self.delta_verifier = DeltaClaimVerifier()

    def verify(
        self,
        answer: str,
        evidence: EvidenceSet,
        derived: tuple[str, ...] | list[str] = (),
    ) -> VerificationReport:
        """
        Args:
            answer: 待校验答案
            evidence: 生成时使用的同一份证据
            derived: **派生结论行**（差值与百分比）。这些行不参与字面/数值匹配，
                改由 :class:`DeltaClaimVerifier` 从引用片段重算。
        """
        parsed = self.parser.parse(answer)
        derived_texts = {_normalize(text) for text in derived}
        plain = [claim for claim in parsed if _normalize(claim.text) not in derived_texts]
        computed = [claim for claim in parsed if _normalize(claim.text) in derived_texts]

        issues: list[VerificationIssue] = []
        issues.extend(self.format_verifier.check(parsed, evidence))
        issues.extend(self.claim_verifier.check(plain, evidence))
        issues.extend(self.numeric_verifier.check(plain, evidence))
        issues.extend(self.delta_verifier.check(computed, evidence))

        valid_ids = _valid_citation_ids(evidence)
        verified_citation_ids = sorted(
            {
                citation
                for claim in parsed
                for citation in claim.citation_ids
                if citation in valid_ids
            },
            key=lambda citation: int(citation[1:]),
        )

        status = (
            VerificationStatus.FAIL
            if any(issue.severity == _ERROR_SEVERITY for issue in issues)
            else VerificationStatus.PASS
        )

        return VerificationReport(
            status=status,
            claims=[Claim(text=claim.text, citation_ids=claim.citation_ids) for claim in parsed],
            issues=issues,
            verified_citation_ids=verified_citation_ids,
            created_at=utc_now(),
        )
