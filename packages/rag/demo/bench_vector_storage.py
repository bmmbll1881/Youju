"""向量存储形态基准：量化「JSON 文本 vs 二进制 BLOB vs 扫描」的真实成本。

为什么单独写这个脚本
--------------------
`docs/design/vector-store-migration.md` 的核心结论建立在两组数字上：

* 5 万 chunk 时 **JSON 解析 5,517 ms**，而余弦扫描只有 **2.0 ms**；
* 同一批向量改成行级 BLOB 后解析降到 **64.6 ms**（85×）。

这类结论必须**可复现**，否则只是拍脑袋。改任何存储方案前，先在本机跑一遍：

    uv run python packages/rag/demo/bench_vector_storage.py
    uv run python packages/rag/demo/bench_vector_storage.py --sizes 10000 100000 1000000 --dim 1024

知识点：**性能决策要先找瓶颈，而不是先换组件**。这里把总耗时拆成三段
（序列化 / 反序列化 / 打分），就能看出「换 ANN」优化的是哪一段、占多少比例。
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np


def _time_it(func, repeat: int = 3) -> float:
    """跑 ``repeat`` 次取最小值，减少机器抖动对结论的干扰。"""
    best = float("inf")
    for _ in range(repeat):
        started = time.perf_counter()
        func()
        best = min(best, time.perf_counter() - started)
    return best


def bench(size: int, dim: int, top_k: int) -> dict[str, float]:
    """对一种规模返回各阶段耗时（毫秒）与体积（MB）。"""
    rng = np.random.default_rng(0)
    matrix = rng.random((size, dim), dtype=np.float32)

    payloads = matrix.tolist()
    json_blobs = _time_it(lambda: [json.dumps(vector) for vector in payloads], repeat=1)
    decoded = [json.dumps(vector) for vector in payloads]
    json_load = _time_it(lambda: [json.loads(blob) for blob in decoded], repeat=1)

    row_blobs = [row.tobytes() for row in matrix]
    blob_load = _time_it(
        lambda: np.stack([np.frombuffer(row, dtype=np.float32) for row in row_blobs])
    )

    normalized = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    query = rng.random(dim, dtype=np.float32)
    query = query / np.linalg.norm(query)

    def scan() -> None:
        scores = normalized @ query
        np.argpartition(-scores, top_k - 1)[:top_k]

    return {
        "size": float(size),
        "json_dump_ms": json_blobs * 1000,
        "json_load_ms": json_load * 1000,
        "blob_load_ms": blob_load * 1000,
        "scan_ms": _time_it(scan) * 1000,
        "json_mb": sum(len(blob) for blob in decoded) / 1e6,
        "blob_mb": matrix.nbytes / 1e6,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="向量存储形态基准")
    parser.add_argument("--sizes", type=int, nargs="+", default=[10_000, 50_000])
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    print(f"dim={args.dim} top_k={args.top_k}")
    header = (
        f"{'chunks':>8} {'JSON写':>9} {'JSON读':>10} {'BLOB读':>9} {'扫描':>8} "
        f"{'JSON体积':>9} {'BLOB体积':>9} {'读放大':>7}"
    )
    print(header)
    for size in args.sizes:
        row = bench(size, args.dim, args.top_k)
        speedup = row["json_load_ms"] / max(row["blob_load_ms"], 1e-9)
        print(
            f"{int(row['size']):>8} {row['json_dump_ms']:>8.1f}ms {row['json_load_ms']:>9.1f}ms "
            f"{row['blob_load_ms']:>8.1f}ms {row['scan_ms']:>7.1f}ms "
            f"{row['json_mb']:>8.1f}MB {row['blob_mb']:>8.1f}MB {speedup:>6.1f}×"
        )
    print("\n结论提示：若「JSON读」远大于「扫描」，优先改存储编码；只优化扫描（换 ANN）收益有限。")


if __name__ == "__main__":
    main()
