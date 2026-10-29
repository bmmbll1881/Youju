"""将应用运行结果转换为 RAGAS 评估记录。

检索 trace 只保存 Chunk ID，``ChunkResolver`` 将数据库查询留在离线评估侧，
既不改变线上应用，也方便测试时注入简单的替身对象。
"""

from collections.abc import Callable, Iterable
from typing import Any


def find_trace(
    traces: Iterable[Any],
    stage: str,
    *,
    last: bool = False,
) -> Any | None:
    """从字典或 Pydantic 对象列表中返回指定阶段的 Trace。"""
    found = None
    for trace in traces:
        value = trace.get("stage") if isinstance(trace, dict) else trace.stage
        if value == stage:
            if last:
                found = trace
                continue
            return trace
    return found


def trace_payload(trace: Any | None) -> dict[str, Any]:
    if trace is None:
        return {}
    return trace.get("payload", {}) if isinstance(trace, dict) else trace.payload


def _chunk_text(chunk: Any) -> str:
    return getattr(chunk, "text", None) or getattr(chunk, "contextual_text", "")


def build_record(
    case: dict[str, Any],
    run: dict[str, Any],
    traces: Iterable[Any],
    chunk_resolver: Callable[[list[str]], Iterable[Any]],
    relevant_chunk_ids: list[str] | None = None,
    knowledge_base_id: str | None = None,
    index_version_id: str | None = None,
) -> dict[str, Any]:
    """构造同时供 RAGAS 和项目自定义指标使用的标准记录。"""
    traces = list(traces)
    retrieval = trace_payload(find_trace(traces, "retrieval", last=True))
    verification = trace_payload(find_trace(traces, "answer_verification"))
    hit_payloads = retrieval.get("hits", [])
    chunk_ids = [hit["chunk_id"] for hit in hit_payloads if hit.get("chunk_id")]

    chunks_by_id = {chunk.id: chunk for chunk in chunk_resolver(chunk_ids)}
    contexts = [
        _chunk_text(chunks_by_id[chunk_id])
        for chunk_id in chunk_ids
        if chunk_id in chunks_by_id and _chunk_text(chunks_by_id[chunk_id])
    ]

    return {
        "id": case["id"],
        "user_input": case["question"],
        "retrieved_contexts": contexts,
        "response": run.get("answer") or "",
        "reference": case.get("ground_truth", ""),
        "reference_contexts": case.get("reference_contexts", []),
        "run_id": run.get("id"),
        "knowledge_base": case.get("knowledge_base"),
        "knowledge_base_id": knowledge_base_id,
        "index_version_id": index_version_id,
        "route": run.get("route"),
        "expected_route": case.get("expected_route"),
        "retrieved_chunk_ids": chunk_ids,
        "relevant_chunk_ids": relevant_chunk_ids or case.get("relevant_chunk_ids", []),
        "verification": verification,
        "retrieval_rounds": sum(
            1
            for trace in traces
            if (trace.get("stage") if isinstance(trace, dict) else trace.stage) == "retrieval"
        ),
    }


def build_ragas_dataset(records: list[dict[str, Any]]):
    """创建 RAGAS 数据集；无标准答案的拒答样本不参与答案指标。"""
    try:
        from ragas import EvaluationDataset, SingleTurnSample
    except ImportError as exc:
        raise RuntimeError("未安装 RAGAS，请执行 `uv sync --extra evaluation`。") from exc

    samples = [
        SingleTurnSample(
            user_input=record["user_input"],
            retrieved_contexts=record["retrieved_contexts"],
            response=record["response"],
            reference=record["reference"],
            reference_contexts=record["reference_contexts"],
        )
        for record in records
        if record["reference"]
    ]
    return EvaluationDataset(samples=samples)
