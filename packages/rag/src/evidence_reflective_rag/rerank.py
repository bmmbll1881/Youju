"""候选重排（rerank）：在 RRF 融合之后再按多信号线性打分重排。

为什么不是 cross-encoder：本项目的定位是「零额外依赖的个人可用系统」，
引入 `sentence-transformers`（torch，数百 MB）与 LLM 打分（每次查询多一次
网络往返）都不划算。这里用四个**可解释特征**组合：

- ``dense``：语义余弦（归一化向量已在 [0, 1]）
- ``keyword``：BM25 原始分（按本次候选最大值归一）
- ``coverage``：问题词元被片段覆盖的比例（对「条款号/金额」这类精确查询最有效）
- ``temporal``：问题中的年份/季度是否出现在片段里（缺失直接压到末位）

相比直接把 RRF 分数当最终排序，加入 coverage 与 temporal 能纠正两类典型错误：
RRF 把两个片段的共识抬得太高、以及时间错配的片段仍然排在前列。
"""

from __future__ import annotations

from .bm25 import tokenize
from .schemas import RetrievalHit, RetrievalResult
from .textutil import normalize_temporal_text, temporal_constraints
from .thresholds import RERANK_WEIGHTS


class Reranker:
    """对检索结果做多信号重排；只重排前 ``top_n`` 条，尾部保持原顺序。

    四路权重默认值来自 ``thresholds.RERANK_WEIGHTS``（单一事实来源），容器可按配置注入。
    """

    def __init__(
        self,
        top_n: int = 20,
        weights: tuple[float, float, float, float] = RERANK_WEIGHTS,
    ):
        if top_n < 1:
            raise ValueError("top_n must be at least 1")
        if sum(weights) <= 0:
            raise ValueError("weights must have a positive sum")
        total = sum(weights)
        self.top_n = top_n
        self.weights = tuple(weight / total for weight in weights)

    def rerank(self, question: str, result: RetrievalResult) -> RetrievalResult:
        hits = result.hits
        if len(hits) <= 1:
            return result
        head = hits[: self.top_n]
        tail = hits[self.top_n :]

        question_tokens = set(tokenize(question))
        constraints = temporal_constraints(question)
        max_keyword = max((hit.bm25_score for hit in head), default=0.0)

        scored: list[tuple[float, int, RetrievalHit]] = []
        for index, hit in enumerate(head):
            dense = min(max(hit.dense_score, 0.0), 1.0)
            keyword = (hit.bm25_score / max_keyword) if max_keyword > 0 else 0.0
            tokens = set(tokenize(hit.text))
            coverage = (
                len(question_tokens & tokens) / len(question_tokens) if question_tokens else 0.0
            )
            if not constraints:
                temporal = 0.5
            else:
                normalized = normalize_temporal_text(hit.text)
                matched = all(token in normalized for token in constraints)
                temporal = 1.0 if matched else 0.0

            score = (
                self.weights[0] * dense
                + self.weights[1] * keyword
                + self.weights[2] * coverage
                + self.weights[3] * temporal
            )
            scored.append((score, index, hit))

        # 分数降序；同分按原顺序（保证 deterministic，便于测试与复现）
        scored.sort(key=lambda item: (-item[0], item[1]))

        reordered: list[RetrievalHit] = []
        for rank, (score, _, hit) in enumerate(scored, start=1):
            reordered.append(hit.model_copy(update={"rank": rank, "rerank_score": score}))
        for offset, hit in enumerate(tail, start=len(reordered) + 1):
            reordered.append(hit.model_copy(update={"rank": offset, "rerank_score": 0.0}))

        # 只替换 hits：用 model_copy 保留 index_version_id / query / degraded_embedding /
        # embedding_backend 等字段。重建对象会静默丢掉这些元信息（曾导致降级标记消失、
        # 门控退回语义阈值而误拒答）。
        return result.model_copy(update={"hits": reordered})
