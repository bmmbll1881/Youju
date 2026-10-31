"""抽取式答案生成：句子级选择而非"每个片段各取一句"。

旧实现（每个命中片段取首句拼接）在 ``retrieve_top_k > 1`` 时会把无关片段也拼进答案，
产生引用噪音。这里改为：

1. 把每个命中片段切成句子（去掉 Markdown 标题、列表标记等非事实内容）；
2. 按三类可解释信号打分：
   - ``coverage``：问题词元被句子覆盖的比例（"这句话到底在不在回答这个问题"）；
   - ``bm25``：候选句子集合内的 BM25（奖励"违约金""营业收入"这类稀有词命中）；
   - ``constraint``：问题里的年份/季度是否出现在句子中；
3. 追加句子必须带来**新的问题词元**（边际覆盖），避免把同义重复的句子也拼进来；
4. 引用 ``[S{i}]`` 仍映射 ``EvidenceSet.hits`` 的下标，交给既有 Verifier 校验。

答案始终由**原文整句**组成，天然保留否定表述（"未约定…"），不会引入模型编造。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .bm25 import BM25Index, tokenize
from .schemas import EvidenceSet
from .textutil import normalize_temporal_text, temporal_constraints

_RE_HEADING = re.compile(r"(?m)^\s*#{1,6}\s+.*$")
#: 中文句末标点，或后接空白/行尾的英文 .!?（负向回顾避免切在 "U.S." 这类缩写内部）
_SENTENCE_END = re.compile(r"[。！？]|(?<![A-Za-z]\.[A-Za-z])[.!?](?:\s+|$)")
#: Markdown 列表/序号/引用/表格前缀，属于版式噪声而非事实内容
_RE_LIST_MARKER = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+|>\s*|\|)")
_RE_TABLE_RULE = re.compile(r"^[\s|:-]+$")

#: 问题里表示"并列多个诉求"的连接词（营业收入和净利润 / 毛利率与研发费用 / A、B）
_ASPECT_SEP = re.compile(r"以及|和|与|及|、")
#: 切出来的要素里需要去掉的疑问尾巴
_ASPECT_TAIL = re.compile(r"(分别是多少|分别是|各是多少|是多少|为多少|多少|是什么|吗|呢|？|\?)+$")

#: 追加句子至少要比已选句子多覆盖这么多个问题词元。
#: 取 2 而不是 1：中文 bigram 会跨词边界产生"定提"（约定|提前）这类假重合，
#: 只多 1 个词元基本都是这种噪声，不足以证明该句在回答问题的另一个方面。
_MIN_MARGINAL_TOKENS = 2


def split_sentences(text: str) -> list[str]:
    """把片段切成句子，丢弃标题行、表格分隔线与空句。"""
    cleaned = _RE_HEADING.sub("", text)
    sentences: list[str] = []

    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        # 表格行脱离表头后无法读成一句话，直接跳过（避免把 "| a | b |" 当答案）
        if stripped.startswith("|"):
            continue
        line = _RE_LIST_MARKER.sub("", stripped).strip()
        if not line or _RE_TABLE_RULE.fullmatch(line):
            continue
        start = 0
        for match in _SENTENCE_END.finditer(line):
            piece = line[start : match.end()].strip()
            if piece:
                sentences.append(piece)
            start = match.end()
        tail = line[start:].strip()
        if tail:
            sentences.append(tail)
    return sentences


def split_aspects(question: str) -> list[str]:
    """把"并列多诉求"的问题拆成要素列表，例如"营收和净利润是多少" -> [营收, 净利润]。

    只在连接词两侧都有实际内容（≥2 字）时切分，避免"参与""和尚"这类词内误切；
    最多保留 3 个要素，超出部分不拆（真正复杂的问题应交给多轮/多跳方案）。
    """
    cleaned = question.strip().rstrip("？?。 ")
    parts: list[str] = []
    start = 0
    for match in _ASPECT_SEP.finditer(cleaned):
        left = cleaned[start : match.start()]
        if len(left.strip()) >= 2 and len(cleaned) - match.end() >= 2:
            parts.append(left.strip())
            start = match.end()
    parts.append(cleaned[start:].strip())

    aspects: list[str] = []
    for part in parts:
        aspect = _ASPECT_TAIL.sub("", part).strip("，,、 ")
        if len(aspect) >= 2:
            aspects.append(aspect)
    return aspects if 2 <= len(aspects) <= 3 else []


@dataclass
class SentenceCandidate:
    """一个候选句子及其打分依据（便于在 trace 中解释"为什么选了它"）。"""

    sentence: str
    hit_index: int  # 1-based，对应 [S{i}]
    position: int  # 片段内出现顺序
    coverage: float = 0.0
    bm25: float = 0.0
    constraint: float = 0.0
    dense: float = 0.0
    score: float = 0.0


def _bigrams_of(text: str) -> set[str]:
    compact = re.sub(r"[\W_]+", "", text, flags=re.UNICODE)
    return {compact[index : index + 2] for index in range(len(compact) - 1)}


def _is_near_duplicate(first: str, second: str, threshold: float = 0.85) -> bool:
    left, right = _bigrams_of(first), _bigrams_of(second)
    if not left or not right:
        return False
    return len(left & right) / len(left | right) >= threshold


class AnswerSelector:
    """从证据集中挑选最相关的若干整句，作为抽取式答案。"""

    def __init__(
        self,
        max_sentences: int = 2,
        min_score: float = 0.25,
        score_ratio: float = 0.55,
        weights: tuple[float, float, float, float] = (0.35, 0.25, 0.15, 0.25),
    ):
        if max_sentences < 1:
            raise ValueError("max_sentences must be at least 1")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be within [0, 1]")
        if not 0.0 <= score_ratio <= 1.0:
            raise ValueError("score_ratio must be within [0, 1]")
        if sum(weights) <= 0:
            raise ValueError("weights must have a positive sum")
        self.max_sentences = max_sentences
        self.min_score = min_score
        self.score_ratio = score_ratio
        total = sum(weights)
        self.weights = tuple(weight / total for weight in weights)

    def select(self, question: str, evidence: EvidenceSet) -> list[SentenceCandidate]:
        candidates: list[SentenceCandidate] = []
        for hit_index, hit in enumerate(evidence.hits, start=1):
            for position, sentence in enumerate(split_sentences(hit.text)):
                candidates.append(
                    SentenceCandidate(
                        sentence=sentence,
                        hit_index=hit_index,
                        position=position,
                        dense=hit.dense_score,
                    )
                )
        if not candidates:
            return []

        candidates = self._apply_temporal_constraint(question, candidates)
        if not candidates:
            return []

        # 并列多诉求（"营收和净利润"）先逐要素取句，保证每个诉求都有答案而不是
        # 两句都在讲同一件事；取不满两条或问题不并列时退回贪心选择。
        aspects = split_aspects(question)
        if aspects and len(candidates) > 1:
            per_aspect = self._per_aspect(question, aspects, candidates)
            if len(per_aspect) >= 2:
                return per_aspect

        self._score(question, question, candidates)
        return self._pick(question, candidates)

    def _per_aspect(
        self, question: str, aspects: list[str], candidates: list[SentenceCandidate]
    ) -> list[SentenceCandidate]:
        """按要素顺序各取一句最相关的整句；同一句只出现一次。"""
        chosen: list[SentenceCandidate] = []
        for aspect in aspects[: self.max_sentences]:
            self._score(aspect, question, candidates)
            ranked = sorted(
                candidates, key=lambda item: (-item.score, item.hit_index, item.position)
            )
            if not ranked:
                continue
            floor = max(self.min_score, ranked[0].score * self.score_ratio)
            for candidate in ranked:
                if candidate.score < floor:
                    break
                if any(candidate is other for other in chosen):
                    continue
                if any(_is_near_duplicate(candidate.sentence, other.sentence) for other in chosen):
                    continue
                chosen.append(candidate)
                break
        return chosen

    @staticmethod
    def _apply_temporal_constraint(
        question: str, candidates: list[SentenceCandidate]
    ) -> list[SentenceCandidate]:
        """问题带时间约束时，优先保留满足约束的句子；全都不满足才退回全集。"""
        constraints = temporal_constraints(question)
        if not constraints:
            return candidates
        kept = [
            candidate
            for candidate in candidates
            if all(token in normalize_temporal_text(candidate.sentence) for token in constraints)
        ]
        return kept or candidates

    def _score(
        self, query: str, constraints_text: str, candidates: list[SentenceCandidate]
    ) -> None:
        """按 ``query`` 词元打分；时间约束始终取自**原始问题** ``constraints_text``。"""
        question_tokens = set(tokenize(query))
        constraints = temporal_constraints(constraints_text)
        keyword_scores = BM25Index([candidate.sentence for candidate in candidates]).scores(query)
        max_keyword = max(keyword_scores, default=0.0)

        for candidate, keyword in zip(candidates, keyword_scores, strict=True):
            sentence_tokens = set(tokenize(candidate.sentence))
            coverage = (
                len(question_tokens & sentence_tokens) / len(question_tokens)
                if question_tokens
                else 0.0
            )
            keyword_norm = (keyword / max_keyword) if max_keyword > 0 else 0.0
            if not constraints:
                # 问题没有时间约束时给中性分，避免变相惩罚长句
                constraint = 0.5
            else:
                normalized = normalize_temporal_text(candidate.sentence)
                constraint = 1.0 if all(token in normalized for token in constraints) else 0.0

            candidate.coverage = coverage
            candidate.bm25 = keyword
            candidate.constraint = constraint
            candidate.score = (
                self.weights[0] * coverage
                + self.weights[1] * keyword_norm
                + self.weights[2] * constraint
                + self.weights[3] * min(max(candidate.dense, 0.0), 1.0)
            )

    def _pick(self, question: str, candidates: list[SentenceCandidate]) -> list[SentenceCandidate]:
        """按分数选句，但追加句子必须带来新的问题词元，避免拼接同义重复内容。"""
        best = max(candidate.score for candidate in candidates)
        floor = max(self.min_score, best * self.score_ratio)
        question_tokens = set(tokenize(question))

        ordered = sorted(
            candidates,
            key=lambda item: (-item.score, item.hit_index, item.position),
        )

        selected: list[SentenceCandidate] = []
        covered: set[str] = set()
        for candidate in ordered:
            if len(selected) >= self.max_sentences or candidate.score < floor:
                break
            if any(_is_near_duplicate(candidate.sentence, other.sentence) for other in selected):
                continue
            sentence_tokens = set(tokenize(candidate.sentence))
            new_question_tokens = (question_tokens & sentence_tokens) - covered
            # 第一句无条件入选；后续句子必须补上足量尚未覆盖的问题词元
            if selected and len(new_question_tokens) < _MIN_MARGINAL_TOKENS:
                continue
            selected.append(candidate)
            covered |= question_tokens & sentence_tokens

        # 输出顺序按证据名次与原始位置，便于与 [S1]/[S2] 对照阅读
        selected.sort(key=lambda item: (item.hit_index, item.position))
        return selected


class ExtractiveAnswerClient:
    """对外保持既有契约的抽取式生成器：``generate(question, evidence)``。"""

    def __init__(
        self,
        selector: AnswerSelector | None = None,
        max_sentences: int = 2,
        min_score: float = 0.25,
        score_ratio: float = 0.55,
    ):
        self.selector = selector or AnswerSelector(
            max_sentences=max_sentences,
            min_score=min_score,
            score_ratio=score_ratio,
        )

    def render(self, question: str, evidence: EvidenceSet) -> str:
        selected = self.selector.select(question, evidence)
        if not selected:
            return "证据不足。"
        return "\n".join(f"{candidate.sentence} [S{candidate.hit_index}]" for candidate in selected)

    async def generate(self, question: str, evidence: EvidenceSet) -> str:
        return self.render(question, evidence)
