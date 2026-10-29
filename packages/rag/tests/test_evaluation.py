from datetime import UTC, datetime

import pytest

from evaluation.adapters import build_ragas_dataset, build_record
from evaluation.metrics import custom_metrics_for_record, summarize_custom_metrics
from evaluation.ragas_adapter import repair_json_text
from evaluation.report import load_jsonl, save_csv, save_json
from evaluation.runner import HttpEvaluationRunner, resolve_relevant_chunk_ids
from evidence_reflective_rag.schemas import TraceEvent


class _Chunk:
    def __init__(self, chunk_id, text):
        self.id = chunk_id
        self.text = text
        self.contextual_text = f"Context: {text}"


def _trace(stage, payload):
    return TraceEvent(
        run_id="run_1",
        sequence=1,
        stage=stage,
        payload=payload,
        created_at=datetime.now(UTC),
    )


def test_build_record_resolves_contexts_by_chunk_id():
    case = {
        "id": "qa_1",
        "question": "What?",
        "ground_truth": "Answer",
        "reference_contexts": ["Answer"],
        "expected_route": "success",
        "relevant_chunk_ids": ["chunk_1"],
    }
    run = {"id": "run_1", "answer": "Answer [S1]", "route": "success"}
    traces = [
        _trace("retrieval", {"hits": [{"chunk_id": "chunk_1"}]}),
        _trace("answer_verification", {"status": "pass", "issues": []}),
    ]
    record = build_record(case, run, traces, lambda ids: [_Chunk("chunk_1", "Answer")])
    assert record["retrieved_contexts"] == ["Answer"]
    assert record["retrieval_rounds"] == 1
    assert summarize_custom_metrics([record])["verification_pass_rate"] == 1.0
    assert custom_metrics_for_record(record) == {
        "citation_valid": True,
        "verification_passed": True,
        "unsupported_claim_count": 0,
        "route_correct": True,
        "correct_abstention": None,
        "retrieval_recall": 1.0,
        "retrieval_rounds": 1,
    }


def test_build_record_includes_runtime_index_provenance():
    case = {
        "id": "finance_1",
        "knowledge_base": "financial_report",
        "question": "question",
        "expected_route": "success",
        "reference_contexts": ["Answer"],
    }
    run = {"id": "run_runtime", "answer": "Answer [S1]", "route": "success"}
    traces = [_trace("retrieval", {"hits": [{"chunk_id": "chunk_runtime"}]})]

    record = build_record(
        case,
        run,
        traces,
        lambda ids: [_Chunk("chunk_runtime", "Answer")],
        relevant_chunk_ids=["chunk_runtime"],
        knowledge_base_id="kb_runtime",
        index_version_id="index_runtime",
    )

    assert record["knowledge_base_id"] == "kb_runtime"
    assert record["index_version_id"] == "index_runtime"
    assert record["relevant_chunk_ids"] == ["chunk_runtime"]


def test_build_record_uses_final_retrieval_round_for_contexts():
    case = {
        "id": "qa_multi_round",
        "question": "Question",
        "ground_truth": "final",
        "reference_contexts": ["final"],
        "expected_route": "success",
    }
    run = {"id": "run_1", "answer": "final [S1]", "route": "success"}
    traces = [
        _trace("retrieval", {"hits": [{"chunk_id": "first_round"}]}),
        _trace("retrieval", {"hits": [{"chunk_id": "final_round"}]}),
    ]

    record = build_record(
        case,
        run,
        traces,
        lambda ids: [_Chunk("final_round", "final")],
    )

    assert record["retrieved_chunk_ids"] == ["final_round"]
    assert record["retrieval_rounds"] == 2


def test_resolve_relevant_chunk_ids_matches_normalized_reference():
    chunks = [
        _Chunk("finance", "2025年第三季度营业收入为100万元，净利润为20万元。"),
        _Chunk("other", "其他年度数据。"),
    ]

    chunk_ids = resolve_relevant_chunk_ids(
        ["2025 年第三季度营业收入为 100 万元，净利润为 20 万元。"],
        chunks,
    )

    assert chunk_ids == ["finance"]


def test_resolve_relevant_chunk_ids_fails_when_reference_is_missing():
    with pytest.raises(ValueError, match="did not match any indexed chunk"):
        resolve_relevant_chunk_ids(
            ["不存在于当前索引的参考证据。"],
            [_Chunk("finance", "2025年第三季度营业收入为100万元。")],
        )


def test_scenario_evaluation_runner_uses_manifest_ids():
    class _Runner(HttpEvaluationRunner):
        def __init__(self):
            super().__init__(
                "http://example.invalid",
                {
                    "financial_report": {
                        "knowledge_base_id": "kb_runtime",
                        "index_version_id": "index_runtime",
                    }
                },
            )
            self.requests = []

        def _request(self, method, path, body=None):
            self.requests.append((method, path, body))
            if path == "/v1/query":
                return {"run_id": "run_runtime"}
            return {"run": {"id": "run_runtime"}, "traces": []}

    runner = _Runner()
    result = runner.run_case(
        {
            "id": "case_1",
            "knowledge_base": "financial_report",
            "question": "question",
        }
    )

    assert runner.requests[0][2]["knowledge_base_id"] == "kb_runtime"
    assert result["knowledge_base_id"] == "kb_runtime"
    assert result["index_version_id"] == "index_runtime"


def test_report_round_trip_and_custom_metrics(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id":"qa_1"}\n', encoding="utf-8")
    assert load_jsonl(path) == [{"id": "qa_1"}]
    json_path = tmp_path / "report.json"
    csv_path = tmp_path / "report.csv"
    save_json(json_path, {"ok": True})
    save_csv(csv_path, [{"id": "qa_1", "score": 1.0}])
    assert '"ok": true' in json_path.read_text(encoding="utf-8")
    assert "id,score" in csv_path.read_text(encoding="utf-8-sig")


def test_retrieval_recall_sample_count_excludes_abstention_cases():
    summary = summarize_custom_metrics(
        [
            {"relevant_chunk_ids": ["a"], "retrieved_chunk_ids": ["a"]},
            {"relevant_chunk_ids": [], "retrieved_chunk_ids": [], "expected_route": "abstain"},
        ]
    )

    assert summary["retrieval_recall"] == 1.0
    assert summary["retrieval_recall_sample_count"] == 1


def test_build_ragas_dataset_uses_answerable_cases_only():
    dataset = build_ragas_dataset(
        [
            {
                "user_input": "What?",
                "retrieved_contexts": ["Answer"],
                "response": "Answer",
                "reference": "Answer",
                "reference_contexts": ["Answer"],
            },
            {
                "user_input": "Unknown?",
                "retrieved_contexts": [],
                "response": "",
                "reference": "",
                "reference_contexts": [],
            },
        ]
    )
    assert len(dataset.samples) == 1


def test_repair_json_text_removes_markdown_and_thinking_wrappers():
    assert repair_json_text('<think>ignore</think>```json\n{"text":"ok"}\n```') == '{"text": "ok"}'
