from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container

try:
    from .cases import cases
    from .seed_demo import seed_demo
except ImportError:
    from cases import cases
    from seed_demo import seed_demo


#: 问题列表来自 demo/cases.json，与 RAG 测试、Agent 联调 Demo 共用
QUESTIONS = [(case["knowledge_base"], case["question"]) for case in cases()]


def print_run(container: Container, key: str, question: str, kb_id: str) -> None:
    run = asyncio.run(container.agent.query(kb_id, question))
    print("\n" + "=" * 72)
    print(f"Knowledge base: {key}\nQuestion:\n{question}")
    print(f"Route: {run.route.value}\nAnswer: {run.answer or '(no answer)'}\nRun ID: {run.id}")
    print("Trace:")
    for trace in container.repository.list_traces(run.id):
        print(json.dumps(trace.model_dump(mode="json"), ensure_ascii=False, indent=2))
    report = container.repository.get_failure_report(run.id)
    print("Failure report:")
    print(
        "None"
        if report is None
        else json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
    )


def run_demo(data_dir: str | Path, rebuild: bool = False) -> None:
    data_dir = Path(data_dir).resolve()
    manifest = seed_demo(data_dir, rebuild=rebuild)

    container = Container(
        Settings(
            data_dir=data_dir,
            embedding_provider="deterministic",
            retrieve_top_k=1,
            llm_api_key=None,
            enable_reflection=True,
        )
    )
    container.initialize()
    for key, question in QUESTIONS:
        print_run(container, key, question, manifest["knowledge_bases"][key]["knowledge_base_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local financial and contract Q&A demo.")
    parser.add_argument("--data-dir")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    temporary_directory = None
    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        temporary_directory = tempfile.TemporaryDirectory(prefix="evidence-rag-demo-")
        data_dir = Path(temporary_directory.name)
    try:
        run_demo(data_dir, rebuild=args.rebuild)
    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()


if __name__ == "__main__":
    main()
