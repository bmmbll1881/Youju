import asyncio
import math
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel

from .bm25 import BM25Index
from .models import (
    DeterministicEmbeddingClient,
    EmbeddingProviderUnavailable,
    embedding_client_for_index,
)
from .schemas import IndexStatus, RetrievalHit, RetrievalResult


class RetrievalOptions(BaseModel):
    """Dense 检索的可选参数（当前仅承载 top_k，后续可扩展过滤/去重）"""

    top_k: int | None = None


def _cosine(first: list[float], second: list[float]) -> float:
    """计算两个向量的余弦相似度；零范数返回 0.0"""
    if len(first) != len(second):
        raise ValueError("query embedding dimension does not match chunk embedding dimension")
    dot = sum(a * b for a, b in zip(first, second, strict=True))
    norm_a = math.sqrt(sum(a * a for a in first))
    norm_b = math.sqrt(sum(b * b for b in second))
    if math.isclose(norm_a, 0.0, rel_tol=1e-09, abs_tol=1e-09) or math.isclose(
        norm_b, 0.0, rel_tol=1e-09, abs_tol=1e-09
    ):
        return 0.0
    return dot / (norm_a * norm_b)


#: 已经告警过的降级来源（backend@base_url），避免同一原因反复刷 stderr
_DEGRADED_WARNINGS: set[str] = set()


#: 已经告警过的降级来源（backend@base_url），避免同一原因反复刷 stderr
_DEGRADED_WARNINGS: set[str] = set()


@dataclass
class _VectorSnapshot:
    """某索引版本的 chunk 列表、**行已归一化**的 float32 矩阵，以及预建的 BM25 索引。"""

    chunks: list
    matrix: "np.ndarray"
    bm25: "BM25Index"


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
        # 索引版本 -> 向量矩阵的内存快照（LRU）。
        # 动机：每次查询都从 SQLite 读全表并解析 JSON embedding 是检索的主要开销，
        # 实测 1k 条 0.5s、5k 条 2.1s，而真正的余弦计算只要 0.045s/1k。
        self._snapshots: OrderedDict[str, _VectorSnapshot] = OrderedDict()
        self._snapshot_lock = threading.Lock()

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
        degraded = False
        try:
            query_vectors = await client.embed([query])
        except EmbeddingProviderUnavailable as error:
            # 远端嵌入（Ollama / 云端）不可用时默认降级：把查询与片段**都**用本地确定性
            # 向量重算，保证向量空间一致；这只是「能答」，检索质量会下降，因此打标记。
            if getattr(self.settings, "embedding_fallback", "deterministic") != "deterministic":
                raise
            # 降级原因必须可见：否则调用方只看到 degraded_embedding=True，不知道是服务没起、
            # 超时还是模型缺失。按「后端+地址」去重，避免每次查询刷屏。
            key = f"{version.config.get('embedding_backend')}@{version.config.get('embedding_base_url')}"
            if key not in _DEGRADED_WARNINGS:
                _DEGRADED_WARNINGS.add(key)
                print(
                    f"[rag] 嵌入服务不可用（{key}）：{error}；"
                    "本次及后续检索降级为本地确定性向量（检索质量下降）",
                    file=sys.stderr,
                )
            degraded = True
            dim = (
                int(version.config.get("embedding_dimensions", 0))
                or self.settings.embedding_dimensions
            )
            deterministic = DeterministicEmbeddingClient(dim)
            query_vectors = deterministic.embed_sync([query])
        if not query_vectors:
            raise ValueError("query embedding is empty")
        query_vector = query_vectors[0]

        if degraded:
            dim = len(query_vector)
            ordered_chunks, dense_scores = self._degraded_score_chunks(index_id, dim, query_vector)
        else:
            ordered_chunks, dense_scores = self._score_chunks(index_id, query_vector)

        if top_k is None and options is not None:
            top_k = options.top_k
        if top_k is None:
            top_k = self.settings.retrieve_top_k
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        if self.settings.enable_hybrid_search:
            hits = self._hybrid_hits(index_id, ordered_chunks, dense_scores, query, top_k)
        else:
            hits = [
                self._make_hit(chunk, dense_scores[index], rank, bm25_score=0.0, fused_score=0.0)
                for rank, (index, chunk) in enumerate(enumerate(ordered_chunks[:top_k]), start=1)
            ]
        return RetrievalResult(
            index_version_id=index_id,
            hits=hits,
            query=query,
            degraded_embedding=degraded,
            embedding_backend="deterministic"
            if degraded
            else version.config.get("embedding_backend"),
        )

    def _degraded_score_chunks(self, index_id: str, dim: int, query_vector: list[float]):
        """降级检索：用本地确定性向量重算片段，并按索引版本缓存矩阵。

        与正常路径的唯一差别是向量来源；排序、RRF、rerank 全部复用。
        """
        key = f"degraded::{index_id}::{dim}"
        snapshot = self._cached_snapshot(key)
        if snapshot is None:
            chunks = self.repository.load_dense_chunks(index_id)
            if not chunks:
                return [], []
            vectors = DeterministicEmbeddingClient(dim).embed_sync([chunk.text for chunk in chunks])
            matrix = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / np.maximum(norms, 1e-12)
            bm25 = BM25Index(
                [chunk.text for chunk in chunks],
                k1=self.settings.bm25_k1,
                b=self.settings.bm25_b,
            )
            snapshot = _VectorSnapshot(chunks=chunks, matrix=matrix, bm25=bm25)
            self._remember_snapshot(key, snapshot)
        return self._score_with_matrix(snapshot, query_vector)

    def _remember_snapshot(self, key: str, snapshot: _VectorSnapshot) -> None:
        entries = max(1, int(getattr(self.settings, "vector_cache_entries", 2)))
        with self._snapshot_lock:
            self._snapshots[key] = snapshot
            self._snapshots.move_to_end(key)
            while len(self._snapshots) > entries:
                self._snapshots.popitem(last=False)

    def _score_chunks(self, index_id: str, query_vector: list[float]):
        """返回 (按分数降序的 chunks, 对应的 dense 分数)。

        命中缓存时直接用矩阵点积；未命中时**只读一次表**，能缓存就顺手建快照，
        语料过大或缓存关闭时退回逐条余弦计算（与改造前行为一致）。
        """
        snapshot = self._cached_snapshot(index_id)
        if snapshot is not None:
            return self._score_with_matrix(snapshot, query_vector)

        chunks = self.repository.load_dense_chunks(index_id)
        snapshot = self._store_snapshot(index_id, chunks)
        if snapshot is not None:
            return self._score_with_matrix(snapshot, query_vector)

        # 稳定排序：dense_score 降序，同分时保持 ordinal 顺序
        scored = sorted(
            ((-_cosine(query_vector, chunk.embedding), chunk) for chunk in chunks),
            key=lambda item: item[0],
        )
        return [chunk for _, chunk in scored], [-neg for neg, _ in scored]

    @staticmethod
    def _score_with_matrix(snapshot, query_vector: list[float]):
        query = np.asarray(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(query)) or 1.0
        scores = snapshot.matrix @ (query / norm)
        # 与列表版排序等价：分数降序，同分保持 ordinal 顺序（stable）
        order = np.argsort(-scores, kind="stable")
        return [snapshot.chunks[i] for i in order], [float(scores[i]) for i in order]

    def _keyword_scores(self, index_id: str, ordered_chunks: list, query: str) -> list[float]:
        """计算 BM25 分数；命中快照则复用预建索引，避免每次查询重建词表。

        快照按 ordinal 顺序保存 chunks，而这里需要的是**按语义分排序**的顺序，
        因此用 chunk_id 做一次位置映射（O(n)），避免重复分词与词表构建。
        """
        snapshot = self._cached_snapshot(index_id)
        if snapshot is not None and snapshot.bm25 is not None:
            raw = snapshot.bm25.scores(query)
            if len(raw) == len(snapshot.chunks) == len(ordered_chunks):
                position = {chunk.id: index for index, chunk in enumerate(snapshot.chunks)}
                if all(chunk.id in position for chunk in ordered_chunks):
                    return [raw[position[chunk.id]] for chunk in ordered_chunks]
        return BM25Index(
            [chunk.text for chunk in ordered_chunks],
            k1=self.settings.bm25_k1,
            b=self.settings.bm25_b,
        ).scores(query)

    def _cached_snapshot(self, index_id: str) -> _VectorSnapshot | None:
        if not getattr(self.settings, "enable_vector_cache", True):
            return None
        with self._snapshot_lock:
            cached = self._snapshots.get(index_id)
            if cached is not None:
                self._snapshots.move_to_end(index_id)
            return cached

    def _store_snapshot(self, index_id: str, chunks: list) -> _VectorSnapshot | None:
        if not getattr(self.settings, "enable_vector_cache", True):
            return None
        max_chunks = getattr(self.settings, "vector_cache_max_chunks", 50_000)
        if not chunks or len(chunks) > max_chunks:
            # 语料过大时不缓存，避免常驻内存失控
            return None

        matrix = np.asarray([chunk.embedding for chunk in chunks], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
        bm25 = BM25Index(
            [chunk.text for chunk in chunks],
            k1=self.settings.bm25_k1,
            b=self.settings.bm25_b,
        )
        snapshot = _VectorSnapshot(chunks=chunks, matrix=matrix, bm25=bm25)

        entries = max(1, int(getattr(self.settings, "vector_cache_entries", 2)))
        with self._snapshot_lock:
            self._snapshots[index_id] = snapshot
            self._snapshots.move_to_end(index_id)
            while len(self._snapshots) > entries:
                self._snapshots.popitem(last=False)
        return snapshot

    def invalidate_cache(self, index_version_id: str | None = None) -> None:
        """清空向量缓存（不传参数则全清）；重建索引后测试或长驻进程可主动调用。"""
        with self._snapshot_lock:
            if index_version_id is None:
                self._snapshots.clear()
            else:
                self._snapshots.pop(index_version_id, None)

    @staticmethod
    def _make_hit(
        chunk,
        dense_score: float,
        rank: int,
        bm25_score: float = 0.0,
        fused_score: float = 0.0,
    ) -> RetrievalHit:
        return RetrievalHit(
            chunk_id=chunk.id,
            text=chunk.text,
            contextual_text=chunk.contextual_text,
            source=chunk.source,
            dense_score=dense_score,
            rank=rank,
            bm25_score=bm25_score,
            fused_score=fused_score,
        )

    def _hybrid_hits(
        self,
        index_id: str,
        ordered_chunks: list,
        dense_scores: list[float],
        query: str,
        top_k: int,
    ) -> list[RetrievalHit]:
        """Dense + BM25 两路召回，用 RRF 融合排序；关键词一路无命中时退化为纯 Dense。

        RRF 只决定**顺序**：``dense_score`` 始终保存真实余弦值，供证据门控与
        置信度使用（RRF 分数约 1/(k+rank)，量纲不可与阈值 0.20 比较）。
        """
        keyword_scores = self._keyword_scores(index_id, ordered_chunks, query)
        keyword_hits = [index for index, score in enumerate(keyword_scores) if score > 0.0]

        if not keyword_hits:
            return [
                self._make_hit(chunk, dense_scores[index], rank)
                for rank, (index, chunk) in enumerate(enumerate(ordered_chunks[:top_k]), start=1)
            ]

        # dense 路：按当前排序给出名次；bm25 路：按分数降序、同分下标升序
        keyword_hits.sort(key=lambda index: (-keyword_scores[index], index))
        rrf_k = self.settings.rrf_k
        fused_scores = [1.0 / (rrf_k + rank) for rank in range(1, len(ordered_chunks) + 1)]
        for rank, index in enumerate(keyword_hits, start=1):
            fused_scores[index] += 1.0 / (rrf_k + rank)

        order = sorted(range(len(ordered_chunks)), key=lambda index: (-fused_scores[index], index))
        return [
            self._make_hit(
                ordered_chunks[index],
                dense_scores[index],
                rank,
                bm25_score=keyword_scores[index],
                fused_score=fused_scores[index],
            )
            for rank, index in enumerate(order[:top_k], start=1)
        ]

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
            # 任一轮降级就整体标记为降级：下游门控要按降级后的向量空间取阈值，
            # 否则融合一次就把标记丢掉，语义阈值会误杀确定性分数（实测 3 条被误拒答）。
            degraded_embedding=any(getattr(r, "degraded_embedding", False) for r in results),
            embedding_backend=next(
                (
                    "deterministic"
                    if getattr(r, "degraded_embedding", False)
                    else getattr(r, "embedding_backend", None)
                    for r in results
                    if getattr(r, "degraded_embedding", False)
                    or getattr(r, "embedding_backend", None)
                ),
                None,
            ),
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
