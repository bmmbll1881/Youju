import asyncio
import math

from pydantic import BaseModel

from .models import embedding_client_for_index
from .schemas import IndexStatus, RetrievalHit, RetrievalResult


class RetrievalOptions(BaseModel):
    """Dense 检索的可选参数（当前仅承载 top_k，后续可扩展过滤/去重）"""

    top_k: int | None = None


def _cosine(first: list[float], second: list[float]) -> float:
    """计算两个向量的余弦相似度；零范数返回 0.0"""
    if len(first) != len(second):
        raise ValueError("query embedding dimension does not match chunk embedding dimension")
    dot = sum(a * b for a, b in zip(first, second))
    norm_a = math.sqrt(sum(a * a for a in first))
    norm_b = math.sqrt(sum(b * b for b in second))
    if math.isclose(norm_a, 0.0, rel_tol=1e-09, abs_tol=1e-09) or math.isclose(
        norm_b, 0.0, rel_tol=1e-09, abs_tol=1e-09
    ):
        return 0.0
    return dot / (norm_a * norm_b)


class DenseRetriever:
    """
    Dense 检索器。
    查询嵌入必须与索引构建时的向量空间一致：
    默认通过 embedding_client_for_index(settings, index_config) 重建客户端，
    测试可通过 embedding_client_factory 注入 stub。
    """

    def __init__(self, repository, settings, embedding_client_factory=None):
        self.repository = repository
        self.settings = settings
        self.embedding_client_factory = embedding_client_factory or embedding_client_for_index

    def _resolve_index(self, knowledge_base_id: str, index_version_id: str | None):
        """
        解析待检索的索引版本。
        未显式指定时使用活跃索引；无活跃索引返回 None。
        显式指定时校验：存在、属于该知识库、且状态可查询（building/failed 拒绝）。
        """
        if index_version_id is None:
            return self.repository.resolve_active_index(knowledge_base_id)
        version = self.repository.get_index_version(index_version_id)
        if version is None:
            raise ValueError("index version not found")
        if version.knowledge_base_id != knowledge_base_id:
            raise ValueError("index version does not belong to knowledge base")
        if version.status in {IndexStatus.BUILDING, IndexStatus.FAILED}:
            raise ValueError("index version is not queryable")
        return index_version_id

    async def retrieve(
        self,
        knowledge_base_id: str,
        query: str,
        index_version_id: str | None = None,
        top_k: int | None = None,
        options: RetrievalOptions | None = None,
    ) -> RetrievalResult:
        """
        执行 Dense 检索。
        执行流：解析活跃索引 -> Query Embedding -> 加载 Chunks -> 余弦相似度 -> Top-K。
        无活跃索引时返回空结果（index_version_id=None）。
        """
        index_id = self._resolve_index(knowledge_base_id, index_version_id)
        if index_id is None:
            return RetrievalResult(index_version_id=None, hits=[], query=query)

        version = self.repository.get_index_version(index_id)
        # 查询文本使用原始 query（与索引构建时 embedding 的 chunk.text 对齐）
        client = self.embedding_client_factory(self.settings, version.config)
        query_vectors = await client.embed([query])
        if not query_vectors:
            raise ValueError("query embedding is empty")
        query_vector = query_vectors[0]

        chunks = self.repository.load_dense_chunks(index_id)
        # 稳定排序：dense_score 降序，同分时保持 ordinal 顺序（load_dense_chunks 已按 ordinal）
        scored = sorted(
            ((-_cosine(query_vector, chunk.embedding), chunk) for chunk in chunks),
            key=lambda item: item[0],
        )

        if top_k is None and options is not None:
            top_k = options.top_k
        if top_k is None:
            top_k = self.settings.retrieve_top_k
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        hits = [
            RetrievalHit(
                chunk_id=chunk.id,
                text=chunk.text,
                contextual_text=chunk.contextual_text,
                source=chunk.source,
                dense_score=-neg_score,
                rank=rank,
            )
            for rank, (neg_score, chunk) in enumerate(scored[:top_k], start=1)
        ]
        return RetrievalResult(index_version_id=index_id, hits=hits, query=query)

    async def retrieve_many(
        self,
        knowledge_base_id: str,
        queries: list[str],
        index_version_id: str | None = None,
        top_k: int | None = None,
        options: RetrievalOptions | None = None,
    ) -> list[RetrievalResult]:
        """执行 Dense 多查询检索。"""

        # 去重
        unique_queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
        if not unique_queries:
            return []

        # 构建并发任务
        tasks = [
            self.retrieve(
                knowledge_base_id,
                query,
                index_version_id,
                top_k,
                options,
            )
            for query in unique_queries
        ]
        results = await asyncio.gather(*tasks)
        return list(results)

    def _fuse_hits(
        self,
        results: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalHit]:
        """
        核心融合逻辑：
        1. 以 chunk_id 去重。
        2. 同一 chunk 保留最大 dense_score。
        3. 按分数降序、chunk_id 稳定排序。
        4. 重新生成连续 rank。
        5. Top-K 截断。
        """
        if not results:
            return []

        best_hits: dict[str, RetrievalHit] = {}

        for res in results:
            if not res.hits:
                continue

            for hit in res.hits:
                chunk_id = hit.chunk_id

                # 同一 chunk_id 比较分数，保留最高分
                if chunk_id not in best_hits or hit.dense_score > best_hits[chunk_id].dense_score:
                    # 创建一个新的 Hit 对象以避免修改原始对象
                    new_hit = RetrievalHit(
                        chunk_id=hit.chunk_id,
                        text=hit.text,
                        contextual_text=hit.contextual_text,
                        source=hit.source,
                        dense_score=hit.dense_score,
                        rank=hit.rank,
                    )
                    best_hits[chunk_id] = new_hit

        # 转换为列表并排序
        fused_hits = list(best_hits.values())

        # 排序：dense_score 降序，chunk_id 升序（稳定排序）
        fused_hits.sort(key=lambda h: (-h.dense_score, h.chunk_id))

        # 重新生成连续 rank 并截断
        effective_top_k = top_k if top_k is not None else len(fused_hits)
        final_hits = []

        for i, hit in enumerate(fused_hits[:effective_top_k]):
            hit.rank = i + 1
            final_hits.append(hit)

        return final_hits

    def _fused_result(
        self,
        results: list[RetrievalResult],
        top_k: int | None = None,
    ) -> RetrievalResult:
        hits = self._fuse_hits(results, top_k=top_k)
        return RetrievalResult(
            index_version_id=next(
                (r.index_version_id for r in results if r.index_version_id), None
            ),
            hits=hits,
            query="; ".join(r.query for r in results if r.query),
        )

    def fuse_query_results(
        self,
        results: list[RetrievalResult],
        top_k: int | None = None,
    ) -> RetrievalResult:
        """
        融合单次反思中多个查询的检索结果。
        返回融合后的 Hit 列表。
        """
        return self._fused_result(results, top_k=top_k)

    def fuse_round_results(
        self,
        round_results: list[RetrievalResult],
        top_k: int | None = None,
    ) -> RetrievalResult:
        """
        融合多轮检索的结果。
        """
        return self._fused_result(round_results, top_k=top_k)
