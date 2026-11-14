"""评测模块的验证用例：任务校验、执行、指标、汇总与回归对比。

这些用例全部离线（执行器是注入的假函数），因此可以进 CI，不依赖 LLM 或知识库。
"""

from __future__ import annotations

import asyncio
import json

import pytest

from text_react_agent import config as config_module
from text_react_agent.errors import EvaluationError, EvaluationRegression
from text_react_agent.evaluation import (
    CHANGE_ADDED,
    CHANGE_FIXED,
    CHANGE_REGRESSED,
    CHANGE_REMOVED,
    EvalCase,
    EvalOutcome,
    EvalReport,
    EvalRunner,
    EvalSample,
    EvalSuite,
    MetricRecorder,
    assert_no_regression,
    check_expected,
    compare_reports,
)


class StepClock:
    """每次读表前进固定步长，让 duration 可预测（不依赖真实耗时）。"""

    def __init__(self, step: float = 0.5) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        current = self.value
        self.value += self.step
        return current


def make_suite(*cases: EvalCase, name: str = "suite") -> EvalSuite:
    return EvalSuite.from_cases(name, cases)


def make_case(name: str = "case", **kwargs) -> EvalCase:
    payload = {"name": name, "prompt": f"prompt-{name}", "expected": ["ok"]}
    payload.update(kwargs)
    return EvalCase.from_dict(payload)


def make_report(passed_by_name: dict[str, bool], *, suite: str = "suite") -> EvalReport:
    samples = [
        EvalSample(
            name=name,
            category="default",
            status="passed" if passed else "failed",
            passed=passed,
            duration_ms=100.0,
            steps=2,
        )
        for name, passed in passed_by_name.items()
    ]
    return EvalReport(
        suite=suite,
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:01+00:00",
        samples=samples,
        metrics={"duration_ms": {"count": len(samples), "sum": 100.0, "mean": 100.0}},
        fail_under=0.5,
    )


# ---------------------------------------------------------------- 期望匹配


@pytest.mark.parametrize(
    ("output", "expected", "passed"),
    [
        ("Hello World", ["hello", "world"], True),
        ("Found WORLD", {"any": ["missing", "world"]}, True),
        ("item-42", {"regex": [r"item-\d+"]}, True),
        ("hello", {"all": []}, True),
        ("hello", {"all": ["world"]}, False),
        ("hello", {}, True),
        ("hello", None, True),
        ("订单号 A-1", "a-1", True),
    ],
)
def test_check_expected_matrix(output, expected, passed):
    assert check_expected(output, expected) is passed


def test_check_expected_rejects_invalid_specs():
    with pytest.raises(EvaluationError):
        check_expected("x", {"typo": []})
    with pytest.raises(EvaluationError):
        check_expected("x", 42)


# ---------------------------------------------------------------- 任务层


def test_eval_case_from_dict_validates_required_fields():
    assert EvalCase.from_dict({"name": "a", "prompt": "p"}).category == "uncategorized"
    with pytest.raises(EvaluationError):
        EvalCase.from_dict({"prompt": "p"})
    with pytest.raises(EvaluationError):
        EvalCase.from_dict({"name": "a", "prompt": "  "})
    with pytest.raises(EvaluationError):
        EvalCase.from_dict({"name": "a", "prompt": "p", "max_steps": 0})
    with pytest.raises(EvaluationError):
        EvalCase.from_dict({"name": "a", "prompt": "p", "tags": [1]})
    with pytest.raises(EvaluationError):
        EvalCase.from_dict("not-a-mapping")


def test_eval_suite_rejects_empty_and_duplicated_names():
    with pytest.raises(EvaluationError):
        EvalSuite.from_cases("empty", ())
    with pytest.raises(EvaluationError):
        make_suite(make_case("dup"), make_case("dup"))


def test_eval_suite_select_and_filter_tags():
    suite = make_suite(
        make_case("a", tags=["smoke"]),
        make_case("b", tags=["slow"]),
        make_case("c"),
    )
    assert [case.name for case in suite.select(["a", "c"])] == ["a", "c"]
    assert [case.name for case in suite.filter_tags(["smoke"])] == ["a"]
    # 不筛选时原样返回
    assert suite.select(None) is suite
    assert suite.filter_tags([]) is suite
    with pytest.raises(EvaluationError):
        suite.select(["nope"])
    with pytest.raises(EvaluationError):
        suite.filter_tags(["nope"])


def test_eval_suite_loads_from_json(tmp_path):
    payload = {
        "name": "回归套件",
        "cases": [
            {"name": "a", "prompt": "p", "expected": {"all": ["ok"]}},
            {"name": "b", "prompt": "q", "expected": None},
        ],
    }
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    suite = EvalSuite.from_json(path)

    assert suite.name == "回归套件"
    assert len(suite) == 2
    assert suite.cases[1].expected is None


def test_eval_suite_reports_bad_files(tmp_path):
    with pytest.raises(EvaluationError):
        EvalSuite.from_json(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(EvaluationError):
        EvalSuite.from_json(broken)
    wrong_shape = tmp_path / "wrong.json"
    wrong_shape.write_text(json.dumps({"name": "x"}), encoding="utf-8")
    with pytest.raises(EvaluationError):
        EvalSuite.from_json(wrong_shape)


def test_eval_suite_accepts_bare_array(tmp_path):
    path = tmp_path / "bare.json"
    path.write_text(json.dumps([{"name": "a", "prompt": "p"}]), encoding="utf-8")
    assert EvalSuite.from_json(path).name == "bare"


# ---------------------------------------------------------------- 指标层


def test_metric_recorder_aggregates_samples_and_counters():
    recorder = MetricRecorder()
    for value in (10, 20, 30):
        recorder.observe("latency", value)
    recorder.increment("retries", 2)
    recorder.merge({"custom": 0.5})

    snapshot = recorder.snapshot()

    assert snapshot["latency"]["count"] == 3
    assert snapshot["latency"]["mean"] == 20
    assert snapshot["latency"]["p50"] == 20
    assert snapshot["latency"]["max"] == 30
    assert snapshot["retries"]["count"] == 2
    assert snapshot["custom"]["sum"] == 0.5


def test_metric_recorder_is_thread_safe():
    recorder = MetricRecorder()

    def worker() -> None:
        for _ in range(200):
            recorder.observe("ops", 1)

    import threading

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert recorder.snapshot()["ops"]["count"] == 800


# ---------------------------------------------------------------- 执行层


def test_runner_records_pass_and_fail_with_metrics():
    async def fake_agent(case: EvalCase) -> str | EvalOutcome:
        if case.name == "bad":
            return EvalOutcome(output="nope", steps=3, tokens=12, cost_cny=0.002)
        return EvalOutcome(
            output="all ok", steps=2, tokens=8, cost_cny=0.001, metrics={"quality": 0.9}
        )

    suite = make_suite(make_case("good"), make_case("bad"))
    runner = EvalRunner(fake_agent, fail_under=0.5, clock=StepClock())

    report = asyncio.run(runner.run(suite))

    assert report.total == 2
    assert report.passed_count == 1
    assert [sample.status for sample in report.samples] == ["passed", "failed"]
    assert report.samples[0].tokens == 8
    assert report.metrics["duration_ms"]["count"] == 2
    assert report.metrics["tokens"]["sum"] == 20
    assert report.metrics["quality"]["mean"] == 0.9
    assert report.summary["categories"]["uncategorized"]["pass_rate"] == 0.5
    assert report.passed() is True


def test_runner_continues_after_exception_and_marks_error():
    async def fake_agent(case: EvalCase) -> str:
        if case.name == "boom":
            raise RuntimeError("kaboom")
        return "ok"

    suite = make_suite(make_case("ok1"), make_case("boom"), make_case("ok2"))
    report = asyncio.run(EvalRunner(fake_agent, clock=StepClock()).run(suite))

    assert [sample.status for sample in report.samples] == ["passed", "error", "passed"]
    assert "kaboom" in (report.samples[1].error or "")
    assert report.pass_rate == pytest.approx(2 / 3)


def test_runner_accepts_plain_string_output():
    async def fake_agent(case: EvalCase) -> str:
        return "ok"

    report = asyncio.run(EvalRunner(fake_agent, clock=StepClock()).run(make_suite(make_case())))

    assert report.samples[0].passed is True
    assert report.samples[0].steps == 0


def test_runner_treats_expected_error_as_pass():
    async def fake_agent(case: EvalCase) -> str:
        raise ValueError("budget exceeded: 12 > 10")

    case = make_case("expected-failure", expected=["budget exceeded"], expected_error="budget")
    report = asyncio.run(EvalRunner(fake_agent, clock=StepClock()).run(make_suite(case)))

    assert report.samples[0].passed is True
    assert report.samples[0].status == "passed"
    assert report.samples[0].error is None


def test_runner_times_out_single_case():
    async def slow_agent(case: EvalCase) -> str:
        await asyncio.sleep(0.2)
        return "ok"

    runner = EvalRunner(slow_agent, sample_timeout_seconds=0.01, clock=StepClock())
    report = asyncio.run(runner.run(make_suite(make_case())))

    assert report.samples[0].status == "error"
    assert "timeout" in (report.samples[0].error or "")


def test_runner_rejects_suite_larger_than_limit():
    suite = make_suite(make_case("a"), make_case("b"), make_case("c"))

    async def fake_agent(case: EvalCase) -> str:
        return "ok"

    with pytest.raises(EvaluationError):
        asyncio.run(EvalRunner(fake_agent, max_cases=2).run(suite))


def test_runner_notifies_sample_callback():
    seen: list[str] = []

    async def fake_agent(case: EvalCase) -> str:
        return "ok"

    runner = EvalRunner(fake_agent, clock=StepClock(), on_sample=lambda s: seen.append(s.name))
    asyncio.run(runner.run(make_suite(make_case("a"), make_case("b"))))

    assert seen == ["a", "b"]


# ---------------------------------------------------------------- 汇总与存档


def test_report_save_and_load_roundtrip(tmp_path):
    report = make_report({"a": True, "b": False})
    path = report.save(tmp_path / "nested" / "report.json")

    loaded = EvalReport.load(path)

    assert loaded.suite == report.suite
    assert loaded.passed_count == 1
    assert loaded.pass_rate == pytest.approx(0.5)
    assert loaded.to_dict()["schema_version"] == 1
    assert loaded.summary["failed"] == 1


def test_report_rejects_unknown_schema_version(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"schema_version": 99, "results": []}), encoding="utf-8")
    with pytest.raises(EvaluationError):
        EvalReport.load(path)


def test_report_load_reports_missing_and_broken_files(tmp_path):
    with pytest.raises(EvaluationError):
        EvalReport.load(tmp_path / "none.json")
    broken = tmp_path / "broken.json"
    broken.write_text("not json", encoding="utf-8")
    with pytest.raises(EvaluationError):
        EvalReport.load(broken)
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(EvaluationError):
        EvalReport.load(wrong)


def test_report_summary_handles_zero_samples():
    report = EvalReport(suite="empty", started_at="", finished_at="", samples=[])
    assert report.pass_rate == 0.0
    assert report.summary["average_steps"] == 0.0
    assert report.summary["duration_ms"] == {}


# ---------------------------------------------------------------- 回归对比


def test_compare_reports_classifies_every_change_type():
    baseline = make_report({"keep": True, "broken": True, "fixed": False, "removed": True})
    current = make_report({"keep": True, "broken": False, "fixed": True, "added": True})

    comparison = compare_reports(baseline, current)

    assert [item.name for item in comparison.by_change(CHANGE_REGRESSED)] == ["broken"]
    assert [item.name for item in comparison.by_change(CHANGE_FIXED)] == ["fixed"]
    assert [item.name for item in comparison.by_change(CHANGE_ADDED)] == ["added"]
    assert [item.name for item in comparison.by_change(CHANGE_REMOVED)] == ["removed"]
    assert comparison.regression_count == 1
    assert comparison.pass_rate_delta == pytest.approx(0.0)
    assert comparison.gate_passed() is False, "有回归时门禁必须失败"


def test_compare_reports_gate_passes_for_improvement():
    baseline = make_report({"a": True, "b": False})
    current = make_report({"a": True, "b": True})

    comparison = compare_reports(baseline, current)

    assert comparison.pass_rate_delta == pytest.approx(0.5)
    assert comparison.gate_passed() is True
    assert comparison.to_dict()["gate_passed"] is True


def test_compare_reports_tolerance_absorbs_small_drop():
    baseline = make_report({"a": True, "b": True, "c": True, "d": True, "e": True})
    current = make_report({"a": False, "b": True, "c": True, "d": True, "e": True})

    strict = compare_reports(baseline, current, tolerance=0.0)
    assert strict.gate_passed() is False

    # 用例本身回归了，提高容差也不会把 regressed 抹掉
    lenient = compare_reports(baseline, current, tolerance=0.5)
    assert lenient.gate_passed() is False


def test_compare_reports_metric_deltas_and_duration_pct():
    baseline = make_report({"a": True})
    current = make_report({"a": True})
    current.metrics = {"duration_ms": {"count": 1, "sum": 150.0, "mean": 150.0}}

    comparison = compare_reports(baseline, current)

    assert comparison.metric_deltas["duration_ms"] == pytest.approx(50.0)
    assert comparison.duration_delta_pct == pytest.approx(50.0)


def test_assert_no_regression_raises_with_error_code():
    baseline = make_report({"a": True})
    current = make_report({"a": False})

    with pytest.raises(EvaluationRegression) as excinfo:
        assert_no_regression(baseline, current)

    assert excinfo.value.code == "evaluation_regression"
    assert "1 条用例" in str(excinfo.value)


def test_assert_no_regression_returns_comparison_when_green():
    baseline = make_report({"a": True})
    current = make_report({"a": True})

    comparison = assert_no_regression(baseline, current)

    assert comparison.gate_passed() is True


# ---------------------------------------------------------------- 配置


def test_eval_config_defaults_are_sane():
    cfg = config_module.Config.from_env(require_chat_url=False)
    assert 0.0 <= cfg.eval_fail_under <= 1.0
    assert cfg.eval_max_cases > 0
    assert cfg.eval_report_dir
    assert cfg.eval_sample_timeout_seconds > 0
    assert cfg.eval_regression_tolerance >= 0.0
