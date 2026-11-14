"""向量索引：把「按 chunk 求余弦 TopK」从检索器里剥离成可替换的后端。

为什么需要这一层
----------------
改造前向量只存在 ``chunks.embedding``（JSON）里，检索时整表读回、拼矩阵、全量扫描，
并且矩阵快照只能活在**进程内**（多 worker 各存一份、冷启动要重新解析）。

本模块提供两个后端，共用一套接口：

* :class:`ExactVectorIndex` —— 精确余弦（= 改造前的行为），作为质量基线与回退路径；
* :class:`IVFVectorIndex` —— 倒排文件索引（IVF-Flat）：k-means 聚类成 ``nlist`` 个桶，
  查询只扫描最近的 ``nprobe`` 个桶。这是 FAISS/Milvus 里最常见的一类 ANN 结构，
  用 numpy 手写实现，**零新增依赖**，可直接落到磁盘（``.npz``）供多进程共享。

选型理由（面试常问「为什么不用 FAISS / Chroma」）
--------------------------------------------------
* 项目定位是单机、离线可跑、零外部服务；FAISS 是额外 wheel，Chroma 会带入
  onnxruntime 一类重依赖。IVF 用 80 行 numpy 就能表达核心思想，且**行为可测**
  （能精确断言 recall 与「nprobe=nlist 时等价于精确检索」）。
* 接口（``search/count/stats/save/load``）与 FAISS/Qdrant 的语义对齐，
  后续换真实向量库只需新增一个 adapter，不动检索编排。

知识点
------
* **IVF 用空间换时间**：建索引 O(n·d·k·iters)，查询 O(nlist·d + n/nlist·nprobe·d)，
  相比精确检索的 O(n·d) 在 n 大、nprobe 小时显著更快，代价是召回不再是 100%。
* **归一化一次、复用多次**：向量入索引前统一做 L2 归一化，内积即余弦，
  避免每次查询重复算范数。
* **确定性**：k-means 用固定种子 + 固定迭代次数，同输入必然同索引
  （ANN 引擎默认不保证这点，这正是 CI 只跑 exact 的原因）。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

#: 默认聚类数与探测数。nlist 太小退化为全扫描，太大则桶内样本太少（召回变差）。
DEFAULT_NLIST = 32
DEFAULT_NPROBE = 4
#: k-means 迭代上限（固定次数而非「收敛即停」，保证同输入同输出）。
_KMEANS_ITERS = 12
_KMEANS_SEED = 7
#: 低于该规模不做聚类：样本太少时 IVF 的分桶收益为负。
_MIN_IVF_ROWS = 256


def stable_top_k_order(scores: np.ndarray, top_k: int) -> list[int]:
    """返回与 ``np.argsort(-scores, kind="stable")[:top_k]`` **完全一致**的下标。

    知识点：``np.argpartition`` 用 O(N) 把 TopK 元素挪到数组前部（不保证有序），
    再对这 K 个做稳定排序，整体 O(N + K log K)，优于全量排序 O(N log N)。
    难点是**边界同分**：argpartition 对并列元素的选取不稳定，可能与 stable argsort
    选到不同的下标；这里用阈值补齐「严格优于阈值 + 等于阈值且下标更小」的元素，
    保证结果逐位相同（tests/test_hardening.py 有等价性钉子）。

    实现从 ``retrieval.py`` 迁到本模块：索引后端是唯一的「打分」实现处，
    检索层只消费结果；``retrieval`` 仍 re-export 这个名字以保持既有导入路径。
    """
    n = len(scores)
    if top_k >= n:
        return [int(i) for i in np.argsort(-scores, kind="stable")]
    if top_k <= 0:
        return []
    neg = -scores
    part = np.argpartition(neg, kth=top_k - 1)[:top_k]
    threshold = float(neg[part].max())
    # 严格更高分（neg 更小）的全部入选；等于阈值的按下标升序补足到 top_k
    selected = [int(i) for i in np.flatnonzero(neg < threshold)]
    if len(selected) < top_k:
        for index in np.flatnonzero(neg == threshold):
            if len(selected) >= top_k:
                break
            selected.append(int(index))
    selected = selected[:top_k]
    selected.sort(key=lambda index: (-float(scores[index]), index))
    return selected


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """行归一化：让内积等价于余弦相似度。"""
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class VectorIndex(Protocol):
    """向量索引的最小契约（与 FAISS ``IndexFlat`` / Qdrant ``search`` 语义对齐）。"""

    backend: str

    def search(self, vector: Sequence[float], *, top_k: int) -> list[tuple[str, float]]: ...

    def count(self) -> int: ...

    def stats(self) -> dict[str, Any]: ...


class ExactVectorIndex:
    """精确余弦索引：矩阵内积 + 稳定 TopK。等价于改造前的行为。"""

    backend = "exact"

    def __init__(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        self._matrix = _normalize(np.asarray(vectors, dtype=np.float32))
        self._ids = list(ids)
        if len(self._ids) != len(self._matrix):
            raise ValueError("vectors 与 ids 数量不一致")

    def search(self, vector: Sequence[float], *, top_k: int) -> list[tuple[str, float]]:
        if not self._ids or top_k <= 0:
            return []
        query = np.asarray(vector, dtype=np.float32)
        query = query / (float(np.linalg.norm(query)) or 1.0)
        scores = self._matrix @ query
        order = stable_top_k_order(scores, top_k)
        return [(self._ids[i], float(scores[i])) for i in order]

    def count(self) -> int:
        return len(self._ids)

    def stats(self) -> dict[str, Any]:
        return {"backend": self.backend, "count": self.count(), "dim": int(self._matrix.shape[1])}


class IVFVectorIndex:
    """IVF-Flat：k-means 分桶 + 只探测最近的 ``nprobe`` 个桶。

    参数：
        nlist: 桶数量；``nprobe`` 越大越准越慢，``nprobe == nlist`` 时**等价于精确检索**。
    """

    backend = "ivf"

    def __init__(
        self,
        centroids: np.ndarray,
        vectors: np.ndarray,
        list_offsets: np.ndarray,
        list_ids: np.ndarray,
        ids: Sequence[str],
        *,
        nprobe: int = DEFAULT_NPROBE,
    ) -> None:
        self._centroids = np.asarray(centroids, dtype=np.float32)
        self._vectors = np.asarray(vectors, dtype=np.float32)
        self._offsets = np.asarray(list_offsets, dtype=np.int64)
        self._list_ids = np.asarray(list_ids, dtype=np.int64)
        self._ids = list(ids)
        self.nprobe = max(1, min(int(nprobe), len(self._centroids)))

    # -------------------------------------------------------------- 构建
    @classmethod
    def build(
        cls,
        vectors: np.ndarray,
        ids: Sequence[str],
        *,
        nlist: int = DEFAULT_NLIST,
        nprobe: int = DEFAULT_NPROBE,
    ) -> IVFVectorIndex:
        """k-means 分桶并建立倒排表；样本过少时自动退化为 1 个桶（=精确检索）。"""
        matrix = _normalize(np.asarray(vectors, dtype=np.float32))
        total = len(matrix)
        if len(ids) != total:
            raise ValueError("vectors 与 ids 数量不一致")
        if total == 0:
            empty = np.zeros((0, matrix.shape[1] if matrix.ndim == 2 else 0), dtype=np.float32)
            return cls(
                np.zeros((1, empty.shape[1]), dtype=np.float32),
                empty,
                np.array([0, 0]),
                np.zeros(0, dtype=np.int64),
                ids,
                nprobe=1,
            )
        effective = max(1, min(int(nlist), total // max(1, _MIN_IVF_ROWS // 8), total))
        centroids, assignment = _kmeans(matrix, effective)
        order = np.argsort(assignment, kind="stable")
        counts = np.bincount(assignment, minlength=effective)
        offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        return cls(centroids, matrix, offsets, order.astype(np.int64), ids, nprobe=nprobe)

    # -------------------------------------------------------------- 查询
    def search(self, vector: Sequence[float], *, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0 or not self._ids:
            return []
        query = np.asarray(vector, dtype=np.float32)
        query = query / (float(np.linalg.norm(query)) or 1.0)
        # 1) 先和质心比，挑最近的 nprobe 个桶
        centroid_scores = self._centroids @ query
        probe = np.argsort(-centroid_scores, kind="stable")[: self.nprobe]
        # 2) 只在这些桶里做精确内积
        candidates: list[int] = []
        for bucket in probe:
            start, end = int(self._offsets[bucket]), int(self._offsets[bucket + 1])
            candidates.extend(int(i) for i in self._list_ids[start:end])
        if not candidates:
            return []
        positions = np.asarray(candidates, dtype=np.int64)
        scores = self._vectors[positions] @ query
        order = stable_top_k_order(scores, min(top_k, len(positions)))
        return [(self._ids[positions[i]], float(scores[i])) for i in order]

    def count(self) -> int:
        return len(self._ids)

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "count": self.count(),
            "dim": int(self._vectors.shape[1]) if self._vectors.size else 0,
            "nlist": len(self._centroids),
            "nprobe": int(self.nprobe),
        }

    # -------------------------------------------------------------- 持久化
    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            "centroids": self._centroids,
            "vectors": self._vectors,
            "list_offsets": self._offsets,
            "list_ids": self._list_ids,
            "ids": np.asarray(self._ids, dtype=np.str_),
        }


def _kmeans(
    matrix: np.ndarray, k: int, iterations: int = _KMEANS_ITERS
) -> tuple[np.ndarray, np.ndarray]:
    """确定性的 k-means（k-means++ 初始化 + 固定迭代次数）。

    知识点：ANN 的不可复现大多来自初始化与提前收敛；这里固定种子、固定迭代，
    使「同语料 → 同索引 → 同结果」，代价是收敛质量略差（可用 nprobe 补偿）。
    """
    rng = np.random.default_rng(_KMEANS_SEED)
    total = len(matrix)
    k = max(1, min(k, total))
    # k-means++：第一个质心随机，后续按距离平方概率采样（比纯随机初始化更稳）
    centers = [matrix[int(rng.integers(total))]]
    closest = np.sum((matrix - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        total_distance = float(closest.sum())
        if total_distance <= 0:
            centers.append(matrix[int(rng.integers(total))])
        else:
            probabilities = closest / total_distance
            centers.append(matrix[int(rng.choice(total, p=probabilities))])
        closest = np.minimum(closest, np.sum((matrix - centers[-1]) ** 2, axis=1))
    centroids = np.stack(centers).astype(np.float32)

    assignment = np.zeros(total, dtype=np.int64)
    for _ in range(iterations):
        # 距离最近 = 相似度最大（向量已归一化）
        assignment = np.argmax(matrix @ centroids.T, axis=1)
        for bucket in range(len(centroids)):
            members = matrix[assignment == bucket]
            if len(members):
                centroids[bucket] = _normalize(members).mean(axis=0)
        centroids = _normalize(centroids)
    return centroids, assignment


# ---------------------------------------------------------------- 构建 / 存取


def build_vector_index(
    vectors: Sequence[Sequence[float]],
    ids: Sequence[str],
    *,
    engine: str = "exact",
    nlist: int = DEFAULT_NLIST,
    nprobe: int = DEFAULT_NPROBE,
) -> VectorIndex:
    """按引擎名构建索引；未知引擎抛 ValueError（配置错误应当快速失败）。"""
    matrix = np.asarray(vectors, dtype=np.float32)
    if engine == "exact":
        return ExactVectorIndex(matrix, ids)
    if engine == "ivf":
        return IVFVectorIndex.build(matrix, ids, nlist=nlist, nprobe=nprobe)
    raise ValueError(f"unknown vector engine: {engine}")


def default_vector_dir(data_dir: Path | str) -> Path:
    """向量索引的默认目录：与 SQLite 数据同根，便于「复制一个目录就完成迁移」。"""
    return Path(data_dir) / "vectors"


def index_file(vector_dir: Path, index_version_id: str) -> Path:
    """索引文件路径：一个索引版本一个文件（隔离即分区，见设计文档 INV-3）。"""
    return Path(vector_dir) / f"{index_version_id}.vector.npz"


def save_vector_index(index: VectorIndex, path: Path) -> Path:
    """落盘为 ``.npz``（禁止 pickle：反序列化任意对象是代码执行风险）。"""
    arrays = index.to_arrays()  # type: ignore[attr-defined]
    meta = {
        "backend": index.backend,
        "nprobe": int(getattr(index, "nprobe", 0)),
        "count": index.count(),
        "stats": index.stats(),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, meta=np.asarray(json.dumps(meta)), **arrays)
    return target


def load_vector_index(path: Path, *, nprobe: int | None = None) -> VectorIndex | None:
    """加载索引；文件缺失或损坏返回 ``None``，由调用方回退到精确检索（不抛异常）。"""
    target = Path(path)
    if not target.exists():
        return None
    try:
        with np.load(target, allow_pickle=False) as payload:
            meta = json.loads(str(payload["meta"]))
            ids = [str(item) for item in payload["ids"]]
            if meta.get("backend") == "ivf":
                return IVFVectorIndex(
                    payload["centroids"],
                    payload["vectors"],
                    payload["list_offsets"],
                    payload["list_ids"],
                    ids,
                    nprobe=int(meta.get("nprobe", DEFAULT_NPROBE) if nprobe is None else nprobe),
                )
            return ExactVectorIndex(payload["vectors"], ids)
    except (OSError, ValueError, KeyError):
        return None


__all__ = [
    "DEFAULT_NLIST",
    "DEFAULT_NPROBE",
    "ExactVectorIndex",
    "IVFVectorIndex",
    "VectorIndex",
    "build_vector_index",
    "default_vector_dir",
    "index_file",
    "load_vector_index",
    "save_vector_index",
    "stable_top_k_order",
]
