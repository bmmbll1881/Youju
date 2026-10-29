import re

from .schemas import (
    EvidenceDecision,
    EvidenceDecisionType,
    EvidenceSet,
    RetrievalResult,
)

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_QUARTER = re.compile(r"(?:第([一二三四1234])季度|[Qq]([1-4]))")
_QUARTER_NUMBER = {"一": "1", "二": "2", "三": "3", "四": "4"}


def _temporal_constraints(text: str) -> list[str]:
    constraints = _YEAR.findall(text)
    for match in _QUARTER.finditer(text):
        quarter = match.group(1) or match.group(2)
        constraints.append(f"Q{_QUARTER_NUMBER.get(quarter, quarter)}")
    return list(dict.fromkeys(constraints))


def _normalize_temporal_text(text: str) -> str:
    for chinese, digit in _QUARTER_NUMBER.items():
        text = text.replace(f"第{chinese}季度", f"Q{digit}")
    return re.sub(r"[Qq]([1-4])", lambda match: f"Q{match.group(1)}", text)


class EvidenceSetBuilder:
    """从检索结果构建证据集，selected_chunk_ids 与 hits 保持 rank 顺序一致"""

    @staticmethod
    def build(result: RetrievalResult) -> EvidenceSet:
        return EvidenceSet(
            index_version_id=result.index_version_id,
            selected_chunk_ids=[hit.chunk_id for hit in result.hits],
            hits=result.hits,
        )


class EvidenceGate:
    """
    规则证据门：判定检索到的证据是否足以进入答案生成。
    关键契约：evaluate() 不复制、不改写 EvidenceSet——
    Gate 审核的 EvidenceSet 即 Generation 使用、Verifier 检查的同一实例。
    """

    def __init__(self, min_score: float = 0.20, min_hits: int = 1):
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be within [0, 1]")
        if min_hits < 1:
            raise ValueError("min_hits must be at least 1")
        self.min_score = min_score
        self.min_hits = min_hits

    def evaluate(
        self,
        evidence: EvidenceSet,
        question: str | None = None,
    ) -> EvidenceDecision:
        """
        判定顺序：
        无命中 -> retry；Top-1 分数低于 min_score -> retry；
        命中数不足 min_hits -> retry；否则 -> answer。
        confidence 取 Top-1 分数的截断值（无命中为 0.0）。
        """
        hits = evidence.hits
        if not hits:
            return EvidenceDecision(
                decision=EvidenceDecisionType.RETRY,
                reason="no retrieval hits",
                missing_facts=["no retrieval hits were found for the question"],
                confidence=0.0,
            )

        # 混合检索下 Top-1 可能因关键词命中而排在语义更强的片段之前，
        # 因此门控取**全部命中中的最高语义分**，而不是固定看 rank 1。
        top_score = max(hit.dense_score for hit in hits)
        confidence = min(max(top_score, 0.0), 1.0)
        if question:
            evidence_text = _normalize_temporal_text(" ".join(hit.text for hit in hits))
            missing_times = [
                token for token in _temporal_constraints(question) if token not in evidence_text
            ]
            if missing_times:
                return EvidenceDecision(
                    decision=EvidenceDecisionType.RETRY,
                    reason=(
                        "requested time constraints are missing from the "
                        f"retrieved evidence: {', '.join(missing_times)}"
                    ),
                    missing_facts=[
                        f"evidence for {token} was not retrieved" for token in missing_times
                    ],
                    confidence=confidence,
                )

        if top_score < self.min_score:
            return EvidenceDecision(
                decision=EvidenceDecisionType.RETRY,
                reason=f"best dense score {top_score:.3f} is below threshold {self.min_score:.3f}",
                missing_facts=["retrieved chunks are not relevant enough for the question"],
                confidence=confidence,
            )
        if len(hits) < self.min_hits:
            return EvidenceDecision(
                decision=EvidenceDecisionType.RETRY,
                reason=f"only {len(hits)} hits available, at least {self.min_hits} required",
                missing_facts=[f"need at least {self.min_hits} relevant chunks"],
                confidence=confidence,
            )
        return EvidenceDecision(
            decision=EvidenceDecisionType.ANSWER,
            reason="retrieved evidence passes the evidence gate",
            missing_facts=[],
            confidence=confidence,
        )
