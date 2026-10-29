"""针对运行中 RAG API 执行离线评估。"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

from .adapters import build_ragas_dataset, build_record
from .metrics import custom_metrics_for_record, summarize_custom_metrics
from .report import load_jsonl, save_csv, save_json
from .runner import (
    HttpEvaluationRunner,
    build_repository_resolver,
    resolve_relevant_chunk_ids,
)


def _ragas_scores(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if not records:
        return {}, {}
    try:
        from ragas import evaluate
        from ragas.metrics import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except ImportError:
        return {"status": "skipped", "reason": "RAGAS is not installed"}, {}

    answerable_records = [record for record in records if record["reference"]]
    dataset = build_ragas_dataset(answerable_records)
    if not getattr(dataset, "samples", None):
        return {"status": "skipped", "reason": "no samples with ground_truth"}, {}
    provider = os.getenv("RAGAS_PROVIDER", "ollama").lower()
    evaluator = None
    embeddings = None
    skipped_metrics = []
    if provider in {"ollama", "deepseek"}:
        from .ragas_adapter import build_ragas_models

        evaluator, embeddings = build_ragas_models(provider, os.environ)
        if provider == "ollama":
            skipped_metrics.append("context_precision: skipped for Ollama Qwen3 JSON compatibility")
    metric_factories = {
        "faithfulness": lambda: Faithfulness(llm=evaluator),
        "answer_relevancy": lambda: AnswerRelevancy(
            llm=evaluator,
            embeddings=embeddings,
        ),
        "context_recall": lambda: ContextRecall(llm=evaluator),
    }
    if provider != "ollama":
        metric_factories["context_precision"] = lambda: ContextPrecision(llm=evaluator)

    scores_by_metric: dict[str, list[float]] = {}
    per_record: dict[str, dict[str, Any]] = {record["id"]: {} for record in answerable_records}
    metric_errors = []
    for metric_name, metric_factory in metric_factories.items():
        metric_result = None
        last_error = None
        for _ in range(2):
            try:
                metric_result = evaluate(
                    dataset,
                    metrics=[metric_factory()],
                    llm=evaluator,
                    embeddings=embeddings,
                    raise_exceptions=True,
                    batch_size=1,
                )
                break
            except Exception as exc:  # noqa: BLE001 - 单项评估失败后继续执行其他指标
                last_error = exc
        if metric_result is None:
            metric_errors.append(f"{metric_name}: {type(last_error).__name__}: {last_error!r}")
            skipped_metrics.append(f"{metric_name}: failed after 2 attempts")
            continue

        frame = metric_result.to_pandas()
        values = [
            number
            for number in (_json_number(value) for value in frame[metric_name])
            if number is not None
        ]
        if not values:
            metric_errors.append(f"{metric_name}: no numeric result")
            skipped_metrics.append(f"{metric_name}: no numeric result")
            continue
        scores_by_metric[metric_name] = values
        for index, record in enumerate(answerable_records):
            per_record[record["id"]][metric_name] = _json_number(frame.iloc[index][metric_name])

    if not scores_by_metric:
        return {
            "status": "failed",
            "reason": "all RAGAS metrics failed",
            "metric_errors": metric_errors,
        }, {}
    aggregate = {
        "status": "partial" if metric_errors else "completed",
        "scores": {name: sum(values) / len(values) for name, values in scores_by_metric.items()},
    }
    if metric_errors:
        aggregate["metric_errors"] = metric_errors
    if skipped_metrics:
        aggregate["skipped_metrics"] = skipped_metrics
    return aggregate, per_record


def _json_number(value: Any) -> float | None:
    """将 pandas/numpy 标量转换为 JSON 可序列化的数值。"""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if not math.isnan(number) else None


def run_evaluation(
    dataset_path: str | Path,
    output_path: str | Path,
    base_url: str,
    data_dir: str | Path,
    env_file: str | Path | None = None,
    manifest_path: str | Path | None = None,
    with_ragas: bool = False,
) -> dict[str, Any]:
    if with_ragas and env_file:
        try:
            from dotenv import load_dotenv
        except ImportError as exc:
            raise RuntimeError(
                "RAGAS evaluation needs python-dotenv; install the evaluation extra"
            ) from exc
        load_dotenv(Path(env_file), override=False)
    cases = load_jsonl(dataset_path)
    has_logical_knowledge_bases = any("knowledge_base" in case for case in cases)
    if manifest_path is None and has_logical_knowledge_bases:
        manifest_path = Path(data_dir) / "runtime_manifest.json"

    knowledge_bases = {}
    if manifest_path is not None:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        manifest_data_dir = Path(manifest["data_dir"]).resolve()
        if manifest_data_dir != Path(data_dir).resolve():
            raise ValueError(
                "manifest data_dir does not match --data-dir: "
                f"{manifest_data_dir} != {Path(data_dir).resolve()}"
            )
        knowledge_bases = manifest["knowledge_bases"]

    runner = HttpEvaluationRunner(base_url, knowledge_bases=knowledge_bases)
    resolver = build_repository_resolver(data_dir)
    indexed_chunks = {
        key: resolver.repository.load_dense_chunks(value["index_version_id"])
        for key, value in knowledge_bases.items()
    }
    records = []
    for case in cases:
        result = runner.run_case(case)
        key = case.get("knowledge_base")
        relevant_chunk_ids = None
        if key is not None:
            if key not in indexed_chunks:
                raise ValueError(f"knowledge base {key!r} is missing from the runtime manifest")
            if case.get("expected_route") == "success" and not case.get("reference_contexts"):
                raise ValueError(
                    f"answerable evaluation case {case['id']} needs reference_contexts"
                )
            relevant_chunk_ids = resolve_relevant_chunk_ids(
                case.get("reference_contexts", []),
                indexed_chunks[key],
            )
        records.append(
            build_record(
                case,
                result["run"],
                result["traces"],
                resolver,
                relevant_chunk_ids=relevant_chunk_ids,
                knowledge_base_id=result.get("knowledge_base_id"),
                index_version_id=result.get("index_version_id"),
            )
        )

    if with_ragas:
        ragas_summary, ragas_by_id = _ragas_scores(records)
    else:
        ragas_summary = {
            "status": "skipped",
            "reason": "model-based metrics are opt-in; pass --with-ragas to run them",
        }
        ragas_by_id = {}
    for record in records:
        record["custom"] = custom_metrics_for_record(record)
        record["ragas"] = ragas_by_id.get(record["id"])

    report = {
        "dataset": str(dataset_path),
        "base_url": base_url,
        "manifest": str(manifest_path) if manifest_path is not None else None,
        "records": records,
        "custom": summarize_custom_metrics(records),
        "ragas": ragas_summary,
    }
    save_json(output_path, report)
    save_csv(Path(output_path).with_suffix(".csv"), records)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evaluation/datasets/rag_eval.jsonl")
    parser.add_argument("--output", default="evaluation/results/latest.json")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--manifest", default=None)
    parser.add_argument(
        "--with-ragas",
        action="store_true",
        help="Run optional model-based RAGAS metrics in addition to local metrics.",
    )
    parser.add_argument(
        "--env-file",
        default="src/evidence_reflective_rag/.env",
        help="dotenv file containing the RAGAS evaluator credentials",
    )
    args = parser.parse_args()
    report = run_evaluation(
        args.dataset,
        args.output,
        args.base_url,
        args.data_dir,
        args.env_file,
        args.manifest,
        args.with_ragas,
    )
    print(f"evaluated {report['custom']['sample_count']} cases")
    print(f"report: {args.output}")


if __name__ == "__main__":
    main()
