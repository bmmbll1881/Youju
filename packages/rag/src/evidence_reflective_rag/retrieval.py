"""Dense + BM25 混合检索、RRF 融合与多查询/多轮结果融合。

解决的主要问题（面试知识点）
----------------------------
- **融合信号保真**：``_fuse_hits`` 曾重建 ``RetrievalHit`` 时只带 dense_score/rank，
  把 bm25/fused/rerank 信号清零并按 dense 重排，导致下游 rerank 的 ``max_keyword``
  恒为 0、RRF 排序被覆盖（架构不变量：``fused_score`` 是 RRF 分，只用于排序）。
  现在按「同一 chunk 取各信号最大值 / 最优 RRF 名次」合并，有融合信号时按
  ``fused_score`` 降序、否则按 ``dense_score``，``chunk_id`` 稳定 tie-break。
- **Embedding 客户端跨查询复用**：client 的向量缓存是实例字段，若每次查询都
  ``embedding_client_factory(...)`` 新建，跨查询零命中。这里按
  ``(provider, model, base_url, dim, backend, ...)`` 用 ``threading.Lock`` 双重检查
  缓存 client 实例，并让所有后端都走缓存包装（知识点：双重检查锁 / 缓存命中率）。
- **查询结果 TTL 缓存**：默认关闭，键含 index_id + query + top_k + 融合参数；
  索引激活/重建时通过 ``invalidate_cache()`` 联动失效（知识点：缓存一致性）。
- **argpartition TopK**：``np.argpartition`` O(N) 选 TopK 再稳定排序，避免全量
  ``argsort`` O(N log N)；``heapq.nsmallest`` 同理只取需要的 K 个。
"""

from __future__ import annotations

import asyncio
import heapq
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel

from .bm25 import BM25Index
from .cache import TTLCache
from .models import (
    CachedEmbeddingClient,
    DeterministicEmbeddingClient,
    EmbeddingProviderUnavailable,
    embedding_client_for_index,
)
from .observability import get_logger
from .query_rewrite import QueryRewrite, rewrite_query
from .schemas import IndexStatus, RetrievalHit, RetrievalResult
from .vector_store import (
    default_vector_dir,
    index_file,
    load_vector_index,
    stable_top_k_order,
)

_log = get_logger(__name__)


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


# 知识点：``stable_top_k_order`` 已收敛到 ``vector_store``（索引后端是唯一打分处），
# 这里 re-export 以保持既有导入路径 ``from evidence_reflective_rag.retrieval import ...``。
__all__ = ["DenseRetriever", "RetrievalOptions", "stable_top_k_order"]


#: 已经告警过的降级来源（backend@base_url），避免同一原因反复刷日志
_DEGRADED_WARNINGS: set[str] = set()


@dataclass
class _VectorSnapshot:
    """某索引版本的 chunk 列表、行已归一化的 float32 矩阵，以及预建的 BM25 索引。"""

    chunks: list
    matrix: np.ndarray
    bm25: BM25Index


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
        self._snapshots: OrderedDict[str, _VectorSnapshot] = OrderedDict()
        self._snapshot_lock = threading.Lock()
        # 索引版本 -> 落盘的向量索引（IVF/精确），与快照分开缓存：
        # 快照是"从 SQL 现算"，索引是"派生文件"，失效条件不同。
        self._indexes: OrderedDict[str, Any] = OrderedDict()
        self._index_lock = threading.Lock()

        # ---- Embedding 客户端实例缓存（跨查询复用带缓存的 client）----
        # 知识点：CachedEmbeddingClient 的向量缓存在实例上，必须复用同一个实例才能
        # 跨查询命中；按向量空间配置做键，切换后端/模型不会误用旧向量。
        self._client_cache: dict[tuple, Any] = {}
        self._client_lock = threading.Lock()
        # ---- 查询结果 TTL 缓存（默认关闭）----
        self._query_cache: TTLCache | None = None
        if getattr(settings, "enable_query_cache", False):
            self._query_cache = TTLCache(
                maxsize=getattr(settings, "query_cache_size", 256),
                ttl_seconds=getattr(settings, "query_cache_ttl_seconds", 30.0),
            )

    # -------------------------------------------------------------- 客户端/缓存键
    def _client_key(self, version) -> tuple:
        """按 (provider, model, base_url, dim, backend, ...) 生成客户端缓存键。"""
        config = version.config
        return (
            config.get("embedding_backend"),
            str(config.get("embedding_model") or ""),
            str(config.get("embedding_base_url") or ""),
            str(config.get("embedding_dimensions") or ""),
            str(config.get("embedding_algorithm") or ""),
            self.settings.embedding_provider,
            self.settings.embedding_model,
            self.settings.embedding_base_url,
            self.settings.embedding_dimensions,
            self.settings.embedding_send_dimensions,
            self.settings.embedding_batch_size,
            self.settings.embedding_timeout_seconds,
            bool(getattr(self.settings, "enable_embedding_cache", True)),
            getattr(self.settings, "embedding_cache_size", 1024),
            bool(self._secret_key()),
        )

    def _secret_key(self) -> str | None:
        return self.settings.secret("embedding_api_key")

    def _wrap_for_cache(self, raw) -> Any:
        """所有带 backend 的后端（deterministic/ollama/openai）统一走缓存包装。

        已由 factory 包装（openai-compatible）或纯 stub（无 backend）则原样返回。
        """
        if isinstance(raw, CachedEmbeddingClient):
            return raw
        if hasattr(raw, "backend"):
            return CachedEmbeddingClient(
                raw, max_entries=getattr(self.settings, "embedding_cache_size", 1024)
            )
        return raw

    def _get_embedding_client(self, version):
        """双重检查锁：同一向量空间配置复用同一个（带缓存的）客户端实例。"""
        if not getattr(self.settings, "enable_embedding_cache", True):
            return self.embedding_client_factory(self.settings, version.config)
        key = self._client_key(version)
        cached = self._client_cache.get(key)  # 快路径：dict 读在 GIL 下原子
        if cached is not None:
            return cached
        with self._client_lock:
            cached = self._client_cache.get(key)
            if cached is None:
                cached = self._wrap_for_cache(
                    self.embedding_client_factory(self.settings, version.config)
                )
                self._client_cache[key] = cached
            return cached

    def _query_cache_key(self, index_id: str, query: str, top_k: int) -> tuple:
        """键含 index_id + query + top_k + 融合参数；索引版本切换天然不撞键。"""
        return (
            index_id,
            query,
            top_k,
            bool(self.settings.enable_hybrid_search),
            self.settings.rrf_k,
            self.settings.bm25_k1,
            self.settings.bm25_b,
            # 召回策略变更必须换键，否则「刚打开重写却仍返回旧结果」
            bool(getattr(self.settings, "enable_query_rewrite", False)),
            int(getattr(self.settings, "query_rewrite_max_variants", 0)),
            str(getattr(self.settings, "retrieval_unit", "child")),
            str(getattr(self.settings, "retrieval_engine", "exact")),
        )

    # -------------------------------------------------------------- 索引解析
    def _resolve_index(self, knowledge_base_id: str, index_version_id: str | None):
        """解析待检索的索引版本；不可查询状态抛稳定领域语义的 ValueError。"""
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
        """多路召回 → 统一融合 → 父块上下文回填。

        召回通道（按配置开启）：
        1. **Dense 子块**（或父块，视 ``retrieval_unit``）——语义召回，主通道；
        2. **BM25 关键词**——字面精确命中，与 Dense 互补（混合检索）；
        3. **查询重写变体**——归一化/去疑问词/同义扩展/季度归一/并列拆分，
           每个变体各自再走 1+2，相当于把「一种问法」扩成「多种问法」。

        融合规则：先各自按 RRF 排出名次（``_hybrid_hits``），再把多份结果用
        ``_fuse_hits`` 合并（同一 chunk 取各信号最优值，``chunk_id`` 稳定 tie-break），
        最后由重排与门控消费——**门控用的 ``dense_score`` 始终是真实余弦值**。
        """
        # top_k 提前解析：纯 Dense 路径可用它把矩阵排序收窄到 TopK（argpartition）。
        if top_k is None and options is not None:
            top_k = options.top_k
        if top_k is None:
            top_k = self.settings.retrieve_top_k
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        index_id = self._resolve_index(knowledge_base_id, index_version_id)
        if index_id is None:
            return RetrievalResult(index_version_id=None, hits=[], query=query)

        # 查询结果缓存命中：跳过 embed 与打分（默认关闭，命中时行为与直算一致）。
        cache = self._query_cache
        cache_key = self._query_cache_key(index_id, query, top_k) if cache is not None else None
        if cache is not None and cache_key is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                return cached.model_copy(deep=True)

        version = self.repository.get_index_version(index_id)
        rewrite = self._rewrite(query)
        variants = list(rewrite.all_queries)
        client = self._get_embedding_client(version)
        # 知识点：变体一次性批量嵌入（一次 RTT），而不是逐条串行调用。
        degraded, vectors = await self._embed_queries(client, version, variants)

        # 混合检索需要全量名次给 RRF 定序；纯 Dense 只需 TopK，可让后端收窄候选。
        limit = None if self.settings.enable_hybrid_search else self._candidate_depth(top_k)
        per_query: list[RetrievalResult] = []
        for variant, vector in zip(variants, vectors, strict=True):
            hits = self._rank_hits(index_id, version, variant, vector, top_k, limit, degraded)
            per_query.append(
                RetrievalResult(
                    index_version_id=index_id,
                    hits=hits,
                    query=variant,
                    degraded_embedding=degraded,
                )
            )

        if len(per_query) > 1 and getattr(self.settings, "enable_multi_query_fusion", True):
            fused = self._fuse_hits(per_query, top_k)
            hits = self._tag_channels(fused, per_query, rewrite)
        elif per_query:
            # 单查询保持原有路径，避免融合重排改变既有排序（回归护栏）。
            hits = per_query[0].hits
        else:  # pragma: no cover - variants 至少含原始查询
            hits = []

        hits = self._attach_context(index_id, version, query, hits)

        result = RetrievalResult(
            index_version_id=index_id,
            hits=hits,
            query=query,
            degraded_embedding=degraded,
            embedding_backend="deterministic"
            if degraded
            else version.config.get("embedding_backend"),
        )
        if cache is not None and cache_key is not None:
            cache.set(cache_key, result.model_copy(deep=True))
        return result

    # ------------------------------------------------------------ 多路召回：通道实现
    def _rewrite(self, query: str) -> QueryRewrite:
        """按配置决定是否做确定性查询重写（关闭时退化为「只有原查询」）。"""
        if not getattr(self.settings, "enable_query_rewrite", False):
            return QueryRewrite(original=(query or "").strip())
        return rewrite_query(
            query,
            max_variants=int(getattr(self.settings, "query_rewrite_max_variants", 3)),
        )

    def _candidate_depth(self, top_k: int) -> int:
        """候选深度：比较/两跳类问题需要比 ``top_k`` 更深的池子。

        ANN 后端还要再放大：RRF 融合假设两路名次可比，若 dense 只给 ``top_k`` 条、
        BM25 给全量，融合会系统性偏袒关键词路（见 docs/design/vector-store/02-modules.md）。
        """
        depth = top_k
        if getattr(self.settings, "enable_comparison", True):
            depth = max(depth, int(getattr(self.settings, "comparison_top_k", 12)))
        if getattr(self.settings, "retrieval_engine", "exact") != "exact":
            depth *= 4
        return depth

    async def _embed_queries(
        self, client, version, variants: list[str]
    ) -> tuple[bool, list[list[float]]]:
        """批量嵌入全部查询变体；远端不可用时整体降级为本地确定性向量。"""
        try:
            vectors = await client.embed(list(variants))
            if not vectors:
                raise ValueError("query embedding is empty")
            return False, vectors
        except EmbeddingProviderUnavailable as error:
            if getattr(self.settings, "embedding_fallback", "deterministic") != "deterministic":
                raise
            key = f"{version.config.get('embedding_backend')}@{version.config.get('embedding_base_url')}"
            if key not in _DEGRADED_WARNINGS:
                _DEGRADED_WARNINGS.add(key)
                _log.warning(
                    "嵌入服务不可用（%s）：%s；本次及后续检索降级为本地确定性向量",
                    key,
                    error,
                    extra={"event": "embedding_degraded", "backend": key},
                )
            dim = (
                int(version.config.get("embedding_dimensions", 0))
                or self.settings.embedding_dimensions
            )
            return True, DeterministicEmbeddingClient(dim).embed_sync(list(variants))

    def _level(self, version) -> str | None:
        """检索单元：父子分块下只取一级（child 检索 / parent 检索），否则不过滤。"""
        if version.config.get("chunk_strategy") != "parent_child":
            return None
        return str(getattr(self.settings, "retrieval_unit", "child"))

    def _rank_hits(
        self,
        index_id: str,
        version,
        query: str,
        query_vector: list[float],
        top_k: int,
        limit: int | None,
        degraded: bool,
    ) -> list[RetrievalHit]:
        """单查询单通道组的排序：候选生成（Dense）→ 混合融合 / 纯 Dense 截断。"""
        level = self._level(version)
        if degraded:
            ordered_chunks, dense_scores = self._degraded_score_chunks(
                index_id, len(query_vector), query_vector, limit=limit, level=level
            )
        else:
            ordered_chunks, dense_scores = self._vector_candidates(
                version, index_id, query_vector, limit=limit, level=level
            )

        if self.settings.enable_hybrid_search:
            return self._hybrid_hits(
                index_id, ordered_chunks, dense_scores, query, top_k, level=level
            )
        return [
            self._make_hit(chunk, dense_scores[index], rank)
            for rank, (index, chunk) in enumerate(enumerate(ordered_chunks[:top_k]), start=1)
        ]

    def _vector_candidates(
        self,
        version,
        index_id: str,
        query_vector: list[float],
        limit: int | None = None,
        level: str | None = None,
    ) -> tuple[list, list[float]]:
        """候选生成：优先用落盘的向量索引（IVF），不可用则回退精确矩阵扫描。

        知识点：**派生索引可缺省**。索引文件缺失/损坏时静默回退精确检索——
        质量只会更好（精确 = 100% 召回），代价是慢；这比"报错不可用"更符合可用性优先。
        """
        index = self._load_index(version.id)
        if index is not None and index.count():
            depth = index.count() if limit is None else min(limit, index.count())
            raw = index.search(query_vector, top_k=depth)
            if raw:
                chunks = {
                    c.id: c for c in self.repository.load_chunks_by_ids([cid for cid, _ in raw])
                }
                ordered = [chunks[cid] for cid, _ in raw if cid in chunks]
                scores = [score for cid, score in raw if cid in chunks]
                if ordered:
                    return ordered, scores
        return self._score_chunks(index_id, query_vector, limit=limit, level=level)

    def _load_index(self, index_version_id: str):
        """按索引版本加载向量索引（进程内 LRU 缓存；失效由 ``invalidate_cache`` 负责）。"""
        engine = getattr(self.settings, "retrieval_engine", "exact")
        if engine == "exact":
            return None
        cached = self._indexes.get(index_version_id)
        if cached is not None:
            self._indexes.move_to_end(index_version_id)
            return cached
        with self._index_lock:
            cached = self._indexes.get(index_version_id)
            if cached is not None:
                return cached
            path = index_file(default_vector_dir(self.settings.data_dir), index_version_id)
            index = load_vector_index(path, nprobe=int(getattr(self.settings, "ivf_nprobe", 4)))
            if index is not None:
                self._indexes[index_version_id] = index
                self._indexes.move_to_end(index_version_id)
                while len(self._indexes) > 2:
                    self._indexes.popitem(last=False)
            return index

    def _tag_channels(
        self, hits: list[RetrievalHit], per_query: list[RetrievalResult], rewrite: QueryRewrite
    ) -> list[RetrievalHit]:
        """标注每条命中由哪些通道召回，便于解释多路召回的贡献与调参。"""
        labels: dict[str, set[str]] = {}
        for position, result in enumerate(per_query):
            label = (
                "query"
                if position == 0
                else f"rewrite:{rewrite.strategies[position - 1]}"
                if position - 1 < len(rewrite.strategies)
                else "rewrite"
            )
            for hit in result.hits:
                channels = labels.setdefault(hit.chunk_id, set())
                channels.add(label)
                if hit.bm25_score > 0:
                    channels.add("bm25")
        return [
            hit.model_copy(update={"channels": sorted(labels.get(hit.chunk_id, set()))})
            for hit in hits
        ]

    def _attach_context(
        self, index_id: str, version, query: str, hits: list[RetrievalHit]
    ) -> list[RetrievalHit]:
        """回填上下文：子块命中补父块全文；父块命中补最相关的子块原文。

        为什么两个方向都要有：召回粒度与阅读粒度不是一回事。
        子块检索（默认）精度高但上下文碎；父块检索召回更「完整」但定位粗，
        此时把命中的子块附上，调用方既能拿到宽上下文，也能指到具体句子。
        """
        if not hits or not getattr(self.settings, "enable_parent_context", True):
            return hits
        if version.config.get("chunk_strategy") != "parent_child":
            return hits
        unit = str(getattr(self.settings, "retrieval_unit", "child"))

        if unit == "child":
            parent_ids = sorted({hit.parent_chunk_id for hit in hits if hit.parent_chunk_id})
            if not parent_ids:
                return hits
            parents = {c.id: c for c in self.repository.load_chunks_by_ids(parent_ids)}
            return [
                hit.model_copy(update={"context_text": parents[hit.parent_chunk_id].text})
                if hit.parent_chunk_id in parents
                else hit
                for hit in hits
            ]

        # unit == parent：父块召回 → 用词面重合度最高的子块作为精确上下文
        children = self.repository.load_children(index_id)
        if not children:
            return hits
        by_parent: dict[str, list] = {}
        for child in children:
            if child.parent_id:
                by_parent.setdefault(child.parent_id, []).append(child)
        query_chars = set(query or "")
        enriched: list[RetrievalHit] = []
        for hit in hits:
            candidates = by_parent.get(hit.chunk_id) or []
            if not candidates:
                enriched.append(hit)
                continue
            best = max(
                candidates,
                key=lambda child: (len(query_chars & set(child.text)), child.ordinal),
            )
            enriched.append(hit.model_copy(update={"context_text": best.text}))
        return enriched

    def _degraded_score_chunks(
        self,
        index_id: str,
        dim: int,
        query_vector: list[float],
        limit: int | None = None,
        level: str | None = None,
    ):
        """降级检索：用本地确定性向量重算片段，并按索引版本缓存矩阵。"""
        key = self._snapshot_key("degraded", index_id, dim, level)
        snapshot = self._cached_snapshot(key)
        if snapshot is None:
            chunks = (
                self.repository.load_dense_chunks(index_id, level=level)
                if level
                else self.repository.load_dense_chunks(index_id)
            )
            if not chunks:
                return [], []
            vectors = DeterministicEmbeddingClient(dim).embed_sync([chunk.text for chunk in chunks])
            snapshot = self._build_snapshot(chunks, vectors)
            self._remember_snapshot(key, snapshot)
        return self._score_with_matrix(snapshot, query_vector, limit=limit)

    def _build_snapshot(
        self, chunks: list, vectors: list[list[float]] | None = None
    ) -> _VectorSnapshot:
        """构造向量快照：行归一化矩阵 + 预建 BM25。

        知识点：这是**唯一**的快照构造点。改造前三处（正常打分、降级打分、写缓存）
        各写一遍「归一化 + 建 BM25 + 组装」，任何一处改公式都会让三条路径的分数漂移。
        """
        raw = vectors if vectors is not None else [chunk.embedding for chunk in chunks]
        matrix: np.ndarray = np.asarray(raw, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
        bm25 = BM25Index(
            [chunk.text for chunk in chunks],
            k1=self.settings.bm25_k1,
            b=self.settings.bm25_b,
        )
        return _VectorSnapshot(chunks=chunks, matrix=matrix, bm25=bm25)

    def _remember_snapshot(self, key: str, snapshot: _VectorSnapshot) -> None:
        entries = max(1, int(getattr(self.settings, "vector_cache_entries", 2)))
        with self._snapshot_lock:
            self._snapshots[key] = snapshot
            self._snapshots.move_to_end(key)
            while len(self._snapshots) > entries:
                self._snapshots.popitem(last=False)

    def _score_chunks(
        self,
        index_id: str,
        query_vector: list[float],
        limit: int | None = None,
        level: str | None = None,
    ):
        """返回 (按分数降序的 chunks, 对应的 dense 分数)。"""
        key = self._snapshot_key("matrix", index_id, None, level)
        snapshot = self._cached_snapshot(key)
        if snapshot is not None:
            return self._score_with_matrix(snapshot, query_vector, limit=limit)

        chunks = (
            self.repository.load_dense_chunks(index_id, level=level)
            if level
            else self.repository.load_dense_chunks(index_id)
        )
        if not chunks:
            return [], []
        # 知识点：缓存只是加速路径，不是「有没有缓存」的分支——
        # 统一先建成快照（矩阵 + BM25）再打分，避免关闭缓存时走到另一份余弦实现上。
        snapshot = self._store_snapshot(key, chunks) or self._build_snapshot(chunks)
        return self._score_with_matrix(snapshot, query_vector, limit=limit)

    @staticmethod
    def _score_with_matrix(snapshot, query_vector: list[float], limit: int | None = None):
        query = np.asarray(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(query)) or 1.0
        scores = snapshot.matrix @ (query / norm)
        if limit is not None and limit < len(scores):
            # 知识点：只需 TopK 时用 argpartition，避免全量 argsort。
            order = stable_top_k_order(scores, limit)
            return [snapshot.chunks[i] for i in order], [float(scores[i]) for i in order]
        # 与列表版排序等价：分数降序，同分保持 ordinal 顺序（stable）
        full_order = np.argsort(-scores, kind="stable")
        return [snapshot.chunks[i] for i in full_order], [float(scores[i]) for i in full_order]

    def _keyword_scores(
        self, index_id: str, ordered_chunks: list, query: str, level: str | None = None
    ) -> list[float]:
        """计算 BM25 分数；命中快照则复用预建索引，避免每次查询重建词表。"""
        snapshot = self._cached_snapshot(self._snapshot_key("matrix", index_id, None, level))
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

    @staticmethod
    def _snapshot_key(kind: str, index_id: str, dim: int | None, level: str | None) -> str:
        """快照键必须含 level：父子分块下同一版本有父/子两套矩阵，共键会串味。"""
        return f"{kind}::{index_id}::{dim or ''}::{level or 'all'}"

    def _cached_snapshot(self, key: str) -> _VectorSnapshot | None:
        if not getattr(self.settings, "enable_vector_cache", True):
            return None
        with self._snapshot_lock:
            cached = self._snapshots.get(key)
            if cached is not None:
                self._snapshots.move_to_end(key)
            return cached

    def _store_snapshot(self, key: str, chunks: list) -> _VectorSnapshot | None:
        if not getattr(self.settings, "enable_vector_cache", True):
            return None
        max_chunks = getattr(self.settings, "vector_cache_max_chunks", 50_000)
        if not chunks or len(chunks) > max_chunks:
            return None
        snapshot = self._build_snapshot(chunks)
        self._remember_snapshot(key, snapshot)
        return snapshot

    def invalidate_cache(self, index_version_id: str | None = None) -> None:
        """清空向量快照与查询结果缓存（不传参数则全清）。

        生产调用点：``Container`` 把它注册为 ``IngestionService`` 的索引变更回调，
        索引激活/重建后自动失效，避免旧版本结果被继续命中。
        """
        with self._snapshot_lock:
            if index_version_id is None:
                self._snapshots.clear()
            else:
                # 快照键形如 ``matrix::<version>::<level>``，按版本前缀清理
                for key in [k for k in self._snapshots if f"::{index_version_id}::" in k]:
                    self._snapshots.pop(key, None)
        with self._index_lock:
            if index_version_id is None:
                self._indexes.clear()
            else:
                self._indexes.pop(index_version_id, None)
        if self._query_cache is not None:
            self._query_cache.clear()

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
            chunk_level=getattr(chunk, "level", "flat") or "flat",
            parent_chunk_id=getattr(chunk, "parent_id", None),
        )

    def _hybrid_hits(
        self,
        index_id: str,
        ordered_chunks: list,
        dense_scores: list[float],
        query: str,
        top_k: int,
        level: str | None = None,
    ) -> list[RetrievalHit]:
        """Dense + BM25 两路召回，用 RRF 融合排序；关键词一路无命中时退化为纯 Dense。

        RRF 只决定**顺序**：``dense_score`` 始终保存真实余弦值，供证据门控与
        置信度使用（RRF 分数约 1/(k+rank)，量纲不可与阈值 0.20 比较）。
        """
        keyword_scores = self._keyword_scores(index_id, ordered_chunks, query, level=level)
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

        # 知识点：只需要前 top_k 个下标，用 heapq.nsmallest O(N log K) 代替全量 sorted。
        if top_k < len(ordered_chunks):
            order = heapq.nsmallest(
                top_k,
                range(len(ordered_chunks)),
                key=lambda index: (-fused_scores[index], index),
            )
        else:
            order = sorted(
                range(len(ordered_chunks)), key=lambda index: (-fused_scores[index], index)
            )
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
        """执行 Dense 多查询检索。去重 ``dict.fromkeys`` 保持插入序，O(n)。"""
        unique_queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
        if not unique_queries:
            return []
        tasks = [
            self.retrieve(knowledge_base_id, query, index_version_id, top_k, options)
            for query in unique_queries
        ]
        results = await asyncio.gather(*tasks)
        return list(results)

    def _fuse_hits(
        self,
        results: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalHit]:
        """融合多查询/多轮检索结果（保真所有信号）。

        合并规则（知识点：RRF 融合的信号保真 + 稳定排序）：
        1. 以 ``chunk_id`` 去重；同一 chunk 取各信号的**最大值**（fused_score 越大
           代表 RRF 名次越优），text/source 取 dense 最高分那次命中；
        2. 若结果集中存在融合信号（任一 ``fused_score > 0``），按 ``fused_score``
           降序；否则按 ``dense_score`` 降序；``chunk_id`` 做稳定 tie-break；
        3. 重排连续 rank 后 Top-K 截断。

        绝不重建时丢掉 bm25/fused/rerank 字段——否则下游 rerank 的
        ``max_keyword`` 恒为 0，RRF 排序被 dense 覆盖（本次修复的核心缺陷）。
        """
        if not results:
            return []

        best_hits: dict[str, RetrievalHit] = {}
        for res in results:
            for hit in res.hits:
                chunk_id = hit.chunk_id
                if chunk_id not in best_hits:
                    best_hits[chunk_id] = hit.model_copy()
                    continue
                current = best_hits[chunk_id]
                template = hit if hit.dense_score > current.dense_score else current
                best_hits[chunk_id] = template.model_copy(
                    update={
                        "dense_score": max(current.dense_score, hit.dense_score),
                        "bm25_score": max(current.bm25_score, hit.bm25_score),
                        "fused_score": max(current.fused_score, hit.fused_score),
                        "rerank_score": max(current.rerank_score, hit.rerank_score),
                    }
                )

        fused_hits = list(best_hits.values())
        fused_present = any(hit.fused_score > 0.0 for hit in fused_hits)

        def sort_key(hit: RetrievalHit) -> tuple:
            primary = hit.fused_score if fused_present else hit.dense_score
            return (-primary, hit.chunk_id)

        fused_hits.sort(key=sort_key)

        effective_top_k = top_k if top_k is not None else len(fused_hits)
        return [
            hit.model_copy(update={"rank": index})
            for index, hit in enumerate(fused_hits[:effective_top_k], start=1)
        ]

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
        """融合单次反思中多个查询的检索结果。"""
        return self._fused_result(results, top_k=top_k)

    def fuse_round_results(
        self,
        round_results: list[RetrievalResult],
        top_k: int | None = None,
    ) -> RetrievalResult:
        """融合多轮检索的结果。"""
        return self._fused_result(round_results, top_k=top_k)


__all__ = [
    "DenseRetriever",
    "RetrievalOptions",
    "stable_top_k_order",
]
