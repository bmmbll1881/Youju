"""Token 用量与成本：计量、并发隔离、事件流透出。

这些数字会直接出现在 API 响应、SSE 事件和 /metrics 里，算错比没有更糟——
用户会按错误成本做决策，所以加减法、并发隔离、失败路径都要有测试。
"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from text_react_agent import api, openai_compat
from text_react_agent.agent import MaxStepsExceeded, run_agent
from text_react_agent.budget import StepBudget
from text_react_agent.metrics import Metrics
from text_react_agent.usage import (
    UsageMeter,
    current_meter,
    estimate_cost,
    format_cost,
    meter_run,
    record_usage,
)


def test_meter_accumulates_tokens_and_costs():
    meter = UsageMeter()
    meter.add(1000, 500)
    meter.add(2000, 1000)

    assert meter.prompt_tokens == 3000
    assert meter.completion_tokens == 1500
    assert meter.total_tokens == 4500
    assert meter.calls == 2
    assert meter.cost_cny == pytest.approx(
        estimate_cost(1000, 500) + estimate_cost(2000, 1000), rel=1e-6
    )


def test_meter_ignores_empty_usage():
    """有些网关不回 usage，不能因此凭空多算一次调用。"""
    meter = UsageMeter()
    meter.add(None, None)
    meter.add(0, 0)
    assert meter.calls == 0
    assert meter.total_tokens == 0


def test_cost_follows_configured_prices(monkeypatch):
    monkeypatch.setenv("LLM_PRICE_PROMPT_PER_MTOK", "1.0")
    monkeypatch.setenv("LLM_PRICE_COMPLETION_PER_MTOK", "4.0")
    # 100 万 input + 100 万 output = 1.0 + 4.0
    assert estimate_cost(1_000_000, 1_000_000) == pytest.approx(5.0)


def test_invalid_price_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("LLM_PRICE_PROMPT_PER_MTOK", "not-a-number")
    assert estimate_cost(1_000_000, 0) > 0


def test_format_cost_keeps_small_amounts_visible():
    assert format_cost(0) == "¥0"
    assert format_cost(0.000123) == "¥0.000123"
    assert format_cost(1.23456) == "¥1.2346"


def test_record_usage_without_meter_is_a_noop():
    """单独调 call_llm（脚本、测试）时不应崩，也不应影响别处。"""
    assert current_meter() is None
    record_usage(100, 50)
    assert current_meter() is None


def test_nested_meter_run_restores_outer_meter():
    outer = UsageMeter()
    inner = UsageMeter()
    with meter_run(outer) as active_outer:
        record_usage(10, 5)
        with meter_run(inner) as active_inner:
            record_usage(100, 50)
        record_usage(10, 5)
    assert active_outer is outer
    assert active_inner is inner
    assert outer.prompt_tokens == 20
    assert inner.prompt_tokens == 100
    assert current_meter() is None


def test_meters_are_isolated_across_concurrent_tasks():
    """并发请求必须各算各的账，否则 /metrics 的成本会互相污染。"""
    first = UsageMeter()
    second = UsageMeter()

    async def worker(meter: UsageMeter, prompt: int):
        with meter_run(meter):
            record_usage(prompt, 1)
            await asyncio.sleep(0)  # 让出控制权，制造交错
            record_usage(prompt, 1)

    async def main():
        await asyncio.gather(worker(first, 100), worker(second, 999))

    asyncio.run(main())
    assert first.prompt_tokens == 200
    assert second.prompt_tokens == 1998


def _fake_llm_with_usage(prompt_tokens: int = 100, completion_tokens: int = 20):
    async def fake_llm(messages, tools, session_id, step):
        record_usage(prompt_tokens, completion_tokens)
        return "Thought: 直接回答\nFinal Answer: ok"

    return fake_llm


def test_run_agent_fills_usage_sink_and_emits_events():
    usage: dict = {}
    events: list[tuple[str, dict]] = []

    async def on_event(event_type, data):
        events.append((event_type, data))

    answer = asyncio.run(
        run_agent(
            "任意任务",
            "usage-sink",
            llm_call=_fake_llm_with_usage(),
            budget=StepBudget("usage-sink", 3),
            on_event=on_event,
            usage_sink=usage,
        )
    )

    assert answer == "ok"
    assert usage["calls"] == 1
    assert usage["prompt_tokens"] == 100
    assert usage["completion_tokens"] == 20
    assert usage["total_tokens"] == 120
    assert usage["cost_cny"] > 0
    assert "cost_display" in usage

    kinds = [kind for kind, _ in events]
    assert "llm_token_usage" in kinds, "每步用量必须进事件流，前端才能实时看到花费"
    assert "usage_summary" in kinds
    step_usage = next(data for kind, data in events if kind == "llm_token_usage")
    assert step_usage["step"] == 1
    assert step_usage["prompt_tokens"] == 100
    assert step_usage["cost_cny_total"] > 0


def test_usage_is_reported_even_when_the_run_fails():
    """失败请求同样烧了 token，成本必须可见。"""
    usage: dict = {}

    async def exploding_llm(messages, tools, session_id, step):
        record_usage(500, 0)
        raise RuntimeError("boom")

    with pytest.raises(MaxStepsExceeded):
        asyncio.run(
            run_agent(
                "会失败的任务",
                "usage-fail",
                llm_call=exploding_llm,
                budget=StepBudget("usage-fail", 1),
                usage_sink=usage,
            )
        )

    assert usage["calls"] == 1
    assert usage["prompt_tokens"] == 500


def test_run_agent_returns_plain_string_when_no_sink_is_given():
    """不传 usage_sink 时保持原有契约，既有调用方无需改动。"""
    answer = asyncio.run(
        run_agent(
            "任意任务",
            "usage-nosink",
            llm_call=_fake_llm_with_usage(),
            budget=StepBudget("usage-nosink", 3),
        )
    )
    assert isinstance(answer, str)


def test_metrics_accumulates_usage_across_runs():
    metrics = Metrics()
    metrics.note_usage(100, 20, 0.001)
    metrics.note_usage(200, 40, 0.002)

    usage = metrics.snapshot()["usage"]
    assert usage["runs"] == 2
    assert usage["prompt_tokens"] == 300
    assert usage["total_tokens"] == 360
    assert usage["cost_cny"] == pytest.approx(0.003)


def test_openai_usage_shape_is_standard():
    payload = openai_compat._openai_usage(
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    )
    assert payload == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def test_openai_chunk_carries_usage_when_provided():
    chunk = openai_compat._chunk_payload(
        "chatcmpl-1",
        "model",
        0,
        {},
        finish_reason="stop",
        usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    )
    assert chunk["usage"]["total_tokens"] == 3
    assert chunk["choices"][0]["finish_reason"] == "stop"


def test_invoke_response_includes_usage(monkeypatch):
    """`/invoke` 响应带 usage；用桩替换 run_agent，避免测试依赖真实 LLM。"""

    async def fake_run_agent(task, session_id, *, usage_sink=None, **kwargs):
        if usage_sink is not None:
            usage_sink.update(
                {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "total_tokens": 150,
                    "calls": 2,
                    "cost_cny": 0.00048,
                    "cost_display": "¥0.000480",
                }
            )
        return "ok"

    monkeypatch.setattr(api, "run_agent", fake_run_agent)
    with TestClient(api.app) as client:
        body = client.post("/invoke", json={"task": "任务", "session_id": "s-invoke-usage"}).json()

    assert body["result"] == "ok"
    assert body["usage"]["total_tokens"] == 150
    assert body["usage"]["cost_display"] == "¥0.000480"


def test_stream_done_event_includes_usage(monkeypatch):
    async def fake_run_agent(task, session_id, *, usage_sink=None, on_event=None, **kwargs):
        if usage_sink is not None:
            usage_sink.update(
                {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "calls": 1}
            )
        return "ok"

    monkeypatch.setattr(api, "run_agent", fake_run_agent)
    with TestClient(api.app) as client:
        response = client.post("/stream", json={"task": "任务", "session_id": "s-stream-usage"})

    done_payloads = [
        json.loads(block.split("data:", 1)[1].strip())
        for block in response.text.split("\n\n")
        if "event: done" in block
    ]
    assert done_payloads, response.text[:300]
    assert done_payloads[0]["usage"]["total_tokens"] == 15
