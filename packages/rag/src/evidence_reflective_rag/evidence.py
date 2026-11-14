import re

from . import entities
from .comparison import detect as detect_comparison
from .delta import detect as detect_delta
from .multihop import detect as detect_multihop
from .schemas import (
    EvidenceDecision,
    EvidenceDecisionType,
    EvidenceSet,
    RetrievalResult,
)
from .textutil import normalize_temporal_text as _normalize_temporal_text
from .textutil import split_aspects
from .textutil import temporal_constraints as _temporal_constraints
from .textutil import temporal_phrases as _temporal_phrases

#: 是非问句（「是否约定…金额」）。它们问的是「有没有」，不是「具体是多少」，
#: 因此不适用下面的值型检查——否则「未约定…」这种正确否定答案会被误判成缺值。
_YES_NO = re.compile(r"是否|有无|是不是|有没有|能否|可否|需不需要")
#: 追问「具体值」的问题形态（比例/金额/地址/期限……）。这类问题必须有值才算答到，
#: 否则语义相似度会把「主题相关但没给答案」的片段也判成可用证据。
_VALUE_SEEKING = re.compile(
    r"多少|几|比例|百分比|百分率|利率|税率|金额|总价|单价|报价"
    r"|地址|地点|电话|邮箱|编号|账号|日期|期限|多久|多长时间"
)
#: 证据里「值」的形态：阿拉伯数字、带量词的中文数字、地址要素、百分号
_VALUE_TOKEN = re.compile(
    r"\d"
    r"|[一二三四五六七八九十百千万亿两]+(?:年|月|日|元|万元|亿元|个|条|款|项|人|次|天|份)"
    r"|省|市|区|县|路|街|号|室|楼|栋|%|％"
)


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

    def __init__(
        self,
        min_score: float = 0.20,
        min_hits: int = 1,
        enable_value_check: bool = True,
        min_margin: float = 0.0,
    ):
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be within [0, 1]")
        if min_hits < 1:
            raise ValueError("min_hits must be at least 1")
        if not 0.0 <= min_margin <= 1.0:
            raise ValueError("min_margin must be within [0, 1]")
        self.min_score = min_score
        self.min_hits = min_hits
        self.enable_value_check = enable_value_check
        self.min_margin = min_margin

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

        # 门控看的是**即将交给生成的第一条证据**（rerank 之后 rank 1）。
        # 早期版本取「全部命中的最高分」，会被语料里某条无关但字面重合的片段抬高，
        # 导致库外问题也能过门控（实测「质保期」类问题 top1 只有 0.11，但别的片段有 0.15）。
        top_score = hits[0].dense_score
        # 比较/两跳/区间比较不套用余弦分数门槛：这类问题带「哪个/最高/比…增长」等泛化词，
        # 与具体句子的相似度天然偏低，而且归一化余弦可能为负——任何正阈值都会误杀。
        # 相关性由确定性比较器判定：凑不齐两个可比取值它就不作答，不会放过库外问题。
        asks_comparison = (
            detect_comparison(question or "") is not None
            or detect_multihop(question or "")
            or detect_delta(question or "") is not None
        )
        confidence = min(max(top_score, 0.0), 1.0)
        if question:
            raw_evidence = " ".join(hit.text for hit in hits)
            evidence_text = _normalize_temporal_text(raw_evidence)
            missing_times = [
                token for token in _temporal_constraints(question) if token not in evidence_text
            ]
            if missing_times:
                # 原因里带上问句的**原写法**：「缺 2024年第一季度的证据」
                # 比「缺 Q1 的证据」有用得多——用户看的正是自己写的那句话
                phrases = [
                    phrase
                    for phrase in _temporal_phrases(question)
                    if any(token in _normalize_temporal_text(phrase) for token in missing_times)
                ]
                detail = ", ".join(missing_times)
                if phrases:
                    detail = f"{detail}（问句中的{'、'.join(phrases)}）"
                return EvidenceDecision(
                    decision=EvidenceDecisionType.RETRY,
                    reason=(
                        "requested time constraints are missing from the "
                        f"retrieved evidence: {detail}"
                    ),
                    missing_facts=[
                        f"evidence for {token} was not retrieved" for token in missing_times
                    ],
                    confidence=confidence,
                )

            # 产品实体约束：问的是某个具体型号、检索却只召回相近型号时，字符/语义相似度
            # 都会给出高分（X900 与 X300 只差一个数字），但证据里根本没有问的那个实体。
            # 这里按严格型号比对拦住，避免拿邻近产品的数值作答。只约束产品：时间已有上面的
            # 归一约束；机构名的抽取粒度较粗，纳入会误伤合法问句。
            missing_products = [
                entity.text
                for entity in entities.extract(question)
                if entity.kind == entities.PRODUCT and not entities.matches(entity, raw_evidence)
            ]
            if missing_products:
                return EvidenceDecision(
                    decision=EvidenceDecisionType.RETRY,
                    reason=(
                        "requested products are missing from the retrieved evidence: "
                        f"{', '.join(missing_products)}"
                    ),
                    missing_facts=[
                        f"evidence for {name} was not retrieved" for name in missing_products
                    ],
                    confidence=confidence,
                )

            # 值型问题（"比例是多少""地址是什么「）必须有值：语义相似度只能说明」主题相关"，
            # 不能说明「答到了」。判据只看**最相关的那一条**——语料里别的段落有数字，
            # 不能替当前问题背书（否则新增一条带金额的条款会让所有值型拒答失效）。
            top_text = _normalize_temporal_text(hits[0].text)
            if (
                self.enable_value_check
                and not _YES_NO.search(question)
                and _VALUE_SEEKING.search(question)
                and not _VALUE_TOKEN.search(top_text)
            ):
                return EvidenceDecision(
                    decision=EvidenceDecisionType.RETRY,
                    reason=(
                        "the question asks for a specific value, but the retrieved "
                        "evidence contains none"
                    ),
                    missing_facts=["the requested value was not found in the evidence"],
                    confidence=confidence,
                )

        if not asks_comparison and top_score < self.min_score:
            return EvidenceDecision(
                decision=EvidenceDecisionType.RETRY,
                reason=(
                    f"best dense score {top_score:.3f} is below threshold {self.min_score:.3f}"
                ),
                missing_facts=["retrieved chunks are not relevant enough for the question"],
                confidence=confidence,
            )

        # 分差门槛：Top-1 必须明显好于其余候选。
        # 语义嵌入下「主题相关但没答到」的问题，Top-1 与其余分数几乎持平
        # （库外问题实测分差 ≤0.12，正常问题 ≥0.16），这一条能把它们区分开。
        #
        # 但有两类问题天然需要**多个片段同等相关**，套用分差必然误杀：
        # 1) 并列多诉求（「毛利率和研发费用分别是多少」，实测 0.409/0.408/0.408）；
        # 2) 跨片段比较（「哪个季度毛利率最高」，四个季度各一条，分差 0.04）；
        # 3) 两跳与区间比较（要同时拿到两个实体的证据，Top-1 不可能一枝独秀）。
        # 前者交给句子级要素选择兜底，后者交给比较器判断，门控只管「有没有证据」。
        needs_many_hits = bool(split_aspects(question or "")) or asks_comparison
        if self.min_margin > 0 and len(hits) > 1 and not needs_many_hits:
            rest_mean = sum(hit.dense_score for hit in hits[1:]) / (len(hits) - 1)
            margin = top_score - rest_mean
            if margin < self.min_margin:
                return EvidenceDecision(
                    decision=EvidenceDecisionType.RETRY,
                    reason=(
                        f"top evidence margin {margin:.3f} is below {self.min_margin:.3f}; "
                        "the retrieved chunks are all about equally (ir)relevant"
                    ),
                    missing_facts=["no chunk stands out as the answer to this question"],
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
