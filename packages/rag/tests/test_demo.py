"""Demo 数据一致性测试：文档事实、用例预期与知识库路由必须互相自洽。

用例、文档定义都来自 ``demo/cases.json``——Agent 侧读同一份，两端不会各自漂移。
"""

import asyncio
import re

import pytest

from demo.cases import cases, document_map
from demo.seed_demo import DEMO_DIR, DOCUMENTS, seed_demo
from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container

_CITATION = re.compile(r"\s*\[S\d+\]")
EXPECTED_ALIASES = {"financial_report", "contract"}


def _document_text(alias: str) -> str:
    """读取某个知识库对应文档的全文。"""
    definition = DOCUMENTS[alias]
    return (DEMO_DIR / "documents" / definition["filename"]).read_text(encoding="utf-8")


def test_cases_reference_known_documents():
    assert set(DOCUMENTS) == EXPECTED_ALIASES
    assert {case["knowledge_base"] for case in cases()} <= EXPECTED_ALIASES
    assert document_map().keys() == EXPECTED_ALIASES


@pytest.mark.parametrize("case", cases(), ids=[case["id"] for case in cases()])
def test_expected_answers_come_from_the_documents(case):
    """success 用例的答案必须能在源文档中原样找到，防止文档与预期答案脱节。"""
    if case["expected_route"] != "success":
        assert case["expected_answer"] is None
        return

    fragment = _CITATION.sub("", case["expected_answer"]).strip()
    assert fragment in _document_text(case["knowledge_base"]), (
        f"case {case['id']} 的 expected_answer 在源文档中不存在：{fragment}"
    )
    assert case["expected_citations"], f"case {case['id']} 缺少 expected_citations"


def _deterministic_settings(data_dir):
    """离线用例固定用确定性嵌入：不依赖 Ollama/网络，且建库是毫秒级。"""
    return Settings(
        data_dir=data_dir,
        embedding_provider="deterministic",
        retrieve_top_k=1,
        llm_api_key=None,
    )


def test_demo_seed_is_reusable_and_follows_case_routes(tmp_path):
    data_dir = tmp_path / "scenario-data"
    settings = _deterministic_settings(data_dir)
    manifest = seed_demo(data_dir, settings=settings)
    repeated_manifest = seed_demo(data_dir, settings=settings)

    assert repeated_manifest == manifest
    assert set(manifest["knowledge_bases"]) == EXPECTED_ALIASES

    container = Container(settings)
    container.initialize()

    for case in cases():
        kb_id = manifest["knowledge_bases"][case["knowledge_base"]]["knowledge_base_id"]
        run = asyncio.run(container.agent.query(kb_id, case["question"]))

        assert run.route.value == case["expected_route"], case["question"]
        assert run.answer == case["expected_answer"], case["question"]

        traces = container.repository.list_traces(run.id)
        assert any(trace.stage == "retrieval" for trace in traces)

        report = container.repository.get_failure_report(run.id)
        if case["expected_route"] == "success":
            assert report is None
        else:
            assert report is not None
            assert report.failure_type.value == case["expected_failure_type"]
