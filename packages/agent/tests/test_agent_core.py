"""Agent 核心：ReAct 循环、响应解析、工具分派、多轮与长上下文压缩。

这一层是"模型驱动"的部分，测试一律用脚本化 LLM 与桩工具，
把不确定性关在门外：每步的 thought/action 都可预测，断言才有意义。
"""

import asyncio
import json
import time

import httpx
import pytest
from pydantic import ValidationError

from text_react_agent import agent, knowledge_backend, prompts, tool_dispatch
from text_react_agent.agent import MaxStepsExceeded, call_llm, run_agent
from text_react_agent.budget import BudgetExceeded, StepBudget
from text_react_agent.config import MAX_READ_CHARS, MAX_WRITE_CHARS
from text_react_agent.context import SUMMARY_MAX_CHARS, compress_conversation, should_compress
from text_react_agent.parser import parse_response
from text_react_agent.prompts import build_system_prompt
from text_react_agent.tools import (
    LOCAL_TOOL_REGISTRY,
    MCP_TOOL_SPECS,
    TOOL_REGISTRY,
    KnowledgeSearchInput,
    ReadFileInput,
    WriteFileInput,
    execute_tool,
    execute_tool_from_dict,
)


class FakeBudget:
    def __init__(self, limit=10):
        self.limit, self.max_steps = limit, limit
        self.current, self.locked, self.saved = 0, False, []

    def consume(self):
        self.current += 1
        if self.current > self.limit:
            raise BudgetExceeded("budget exhausted")
        return self.current

    def load_history(self):
        return []

    def save_history(self, messages):
        self.saved.append(messages)

    def acquire_lock(self):
        self.locked = True

    def release_lock(self):
        self.locked = False


@pytest.mark.asyncio
async def test_normal_multistep_read_write_workflow():
    replies = iter(
        [
            'Action: write_file\nAction Input: {"path":"note.txt","content":"hello"}',
            'Action: read_file\nAction Input: {"path":"note.txt"}',
            "Final Answer: hello",
        ]
    )

    async def llm(_, __=None, ___="", ____=None):
        return next(replies)

    calls = []

    def tool(name, payload):
        calls.append((name, payload))
        return "ok"

    assert (
        await run_agent(
            "task", "s", max_steps=4, llm_call=llm, tool_executor=tool, budget=FakeBudget()
        )
        == "hello"
    )
    assert [x[0] for x in calls] == ["write_file", "read_file"]


@pytest.mark.asyncio
async def test_parse_failure_recovers():
    replies = iter(["Thought: malformed", "Final Answer: recovered"])

    async def llm(messages, __=None, ___="", ____=None):
        if len(messages) > 2:
            assert "解析" in messages[-1]["content"]
        return next(replies)

    assert await run_agent("task", "s", llm_call=llm, budget=FakeBudget()) == "recovered"


@pytest.mark.asyncio
async def test_tool_validation_failure_is_recoverable():
    replies = iter(
        ['Action: read_file\nAction Input: {"path":"x.txt","extra":1}', "Final Answer: fixed"]
    )
    events = []

    async def llm(_, __=None, ___="", ____=None):
        return next(replies)

    async def emit(event, data):
        events.append((event, data))

    assert await run_agent("task", "s", llm_call=llm, on_event=emit, budget=FakeBudget()) == "fixed"
    assert any(e == "tool_error" for e, _ in events)


@pytest.mark.asyncio
async def test_tool_timeout_is_reported(monkeypatch):
    monkeypatch.setattr(agent, "TOOL_TIMEOUT", 0.01)
    replies = iter(['Action: read_file\nAction Input: {"path":"x.txt"}', "Final Answer: timed out"])

    async def llm(_, __=None, ___="", ____=None):
        return next(replies)

    def slow(*_):
        time.sleep(0.1)

    assert (
        await run_agent("task", "s", llm_call=llm, tool_executor=slow, budget=FakeBudget())
        == "timed out"
    )


@pytest.mark.asyncio
async def test_reaches_max_steps():
    async def llm(_, __=None, ___="", ____=None):
        return 'Action: read_file\nAction Input: {"path":"x.txt"}'

    with pytest.raises(MaxStepsExceeded):
        await run_agent(
            "loop",
            "s",
            max_steps=2,
            llm_call=llm,
            tool_executor=lambda *_: "ok",
            budget=FakeBudget(),
        )


@pytest.mark.asyncio
async def test_existing_budget_limit_wins_over_conflicting_max_steps():
    async def llm(_, __=None, ___="", ____=None):
        return 'Action: read_file\nAction Input: {"path":"x.txt"}'

    budget = FakeBudget(limit=1)
    with pytest.raises(MaxStepsExceeded):
        await run_agent(
            "loop", "s", max_steps=3, llm_call=llm, tool_executor=lambda *_: "ok", budget=budget
        )
    assert budget.current == 1


@pytest.mark.asyncio
async def test_cancelled_run_releases_lock():
    async def llm(_, __=None, ___="", ____=None):
        raise asyncio.CancelledError()

    budget = FakeBudget()
    with pytest.raises(asyncio.CancelledError):
        await run_agent("task", "s", llm_call=llm, budget=budget)
    assert not budget.locked


@pytest.mark.asyncio
async def test_call_llm_retries_transient_errors(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "key")
    monkeypatch.setenv("CHAT_URL", "https://example.test")

    class Client:
        calls = 0

        async def post(self, *_a, **_k):
            self.calls += 1
            if self.calls < 3:
                raise httpx.ReadTimeout("temporary")
            return httpx.Response(
                200,
                request=httpx.Request("POST", "https://example.test"),
                json={"choices": [{"message": {"content": "ok"}}]},
            )

    client = Client()
    monkeypatch.setattr(agent, "get_http_client", lambda: client)

    async def instant_sleep(_):
        return None

    monkeypatch.setattr(agent.asyncio, "sleep", instant_sleep)
    assert await call_llm([]) == "ok" and client.calls == 3


@pytest.mark.asyncio
async def test_call_llm_does_not_retry_permanent_error(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "key")
    monkeypatch.setenv("CHAT_URL", "https://example.test")
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.test"))

    class Client:
        calls = 0

        async def post(self, *_a, **_k):
            self.calls += 1
            return response

    client = Client()
    monkeypatch.setattr(agent, "get_http_client", lambda: client)
    with pytest.raises(httpx.HTTPStatusError):
        await call_llm([])
    assert client.calls == 1


@pytest.mark.asyncio
async def test_call_llm_requires_api_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        await call_llm([])


@pytest.mark.asyncio
async def test_events_are_logged_with_session_step_and_timing(monkeypatch):
    logged = []
    monkeypatch.setattr(
        agent,
        "log_event",
        lambda event, session, step=None, **extra: logged.append((event, session, step, extra)),
    )

    async def llm(_, __=None, ___="", ____=None):
        return "Final Answer: done"

    await run_agent("task", "session-1", max_steps=1, llm_call=llm, budget=FakeBudget())
    assert any(
        event == "step_start" and session == "session-1" and step == 1
        for event, session, step, _ in logged
    )
    complete = next(extra for event, _, _, extra in logged if event == "llm_complete")
    assert complete["duration_ms"] >= 0


def test_parses_final_answer_and_thought():
    result = parse_response("Thought: done\nFinal Answer: created")

    assert result.thought == "done"
    assert result.final_answer == "created"


def test_parses_nested_json_and_braces_in_string():
    result = parse_response(
        "Thought: write\nAction: write_file\n"
        'Action Input: {"path": "note.txt", "content": "{hello}"}'
    )

    assert result.action == "write_file"
    assert result.action_input == {"path": "note.txt", "content": "{hello}"}


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Thought: x", "Action"),
        ("Action: read_file", "Input"),
        ("Action: read_file\nAction Input: {bad}", "Input"),
        ('Action: read_file\nAction Input: prefix {"path": "x.txt"}', "Input"),
        ('Action: read_file\nAction Input: {"path": "x.txt"} extra', "Input"),
    ],
)
def test_rejects_invalid_protocol(response, expected):
    assert expected in parse_response(response).error


def test_accepts_code_fences():
    result = parse_response('```\nAction: read_file\nAction Input: {"path": "x.txt"}\n```')

    assert result.action_input == {"path": "x.txt"}


def test_writes_reads_and_appends_in_workspace(workspace):
    execute_tool_from_dict("write_file", {"path": "nested/note.txt", "content": "first"})
    execute_tool_from_dict(
        "write_file", {"path": "nested/note.txt", "content": " second", "mode": "a"}
    )

    assert execute_tool_from_dict("read_file", {"path": "nested/note.txt"}) == "first second"
    assert (workspace / "nested" / "note.txt").exists()


@pytest.mark.parametrize("path", ["../outside.txt", "C:/outside.txt", "program.exe"])
def test_rejects_unsafe_or_unsupported_path(workspace, path):
    with pytest.raises(ValueError):
        execute_tool_from_dict("write_file", {"path": path, "content": "no"})


def test_read_truncates_content_over_limit(workspace):
    execute_tool_from_dict(
        "write_file", {"path": "large.txt", "content": "a" * (MAX_READ_CHARS + 1)}
    )

    assert execute_tool_from_dict("read_file", {"path": "large.txt"}).startswith(
        "a" * MAX_READ_CHARS
    )


def test_write_truncates_content_over_limit(workspace):
    execute_tool_from_dict(
        "write_file", {"path": "large.txt", "content": "a" * (MAX_WRITE_CHARS + 1)}
    )
    assert (workspace / "large.txt").read_text(encoding="utf-8") == "a" * MAX_WRITE_CHARS


@pytest.mark.parametrize("payload", [None, {}, {"path": 3}, {"path": "x.txt", "content": 3}])
def test_validates_input_types(workspace, payload):
    with pytest.raises(ValueError):
        execute_tool_from_dict("write_file", payload)


def test_rejects_unknown_tool():
    with pytest.raises(ValueError):
        execute_tool("delete_file", {})


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (ReadFileInput, {"path": "note.txt", "unexpected": True}),
        (WriteFileInput, {"path": "note.txt", "content": "x", "unexpected": True}),
    ],
)
def test_models_reject_extra_fields(model, payload):
    with pytest.raises(ValidationError):
        model.model_validate(payload)


@pytest.mark.parametrize("path", ["/tmp/outside.txt", "../outside.txt", "note.exe"])
def test_registry_rejects_unsafe_and_non_whitelisted_paths(workspace, path):
    with pytest.raises(ValueError):
        execute_tool_from_dict("write_file", {"path": path, "content": "x"})


def test_read_cache_is_cleared_after_write(workspace):
    execute_tool_from_dict("write_file", {"path": "cached.txt", "content": "old"})
    assert execute_tool_from_dict("read_file", {"path": "cached.txt"}) == "old"

    (workspace / "cached.txt").write_text("external", encoding="utf-8")
    assert execute_tool_from_dict("read_file", {"path": "cached.txt"}) == "old"

    execute_tool_from_dict("write_file", {"path": "cached.txt", "content": "new"})
    assert execute_tool_from_dict("read_file", {"path": "cached.txt"}) == "new"


def test_registry_truncates_oversized_write_and_logs(workspace, capsys):
    result = execute_tool_from_dict(
        "write_file", {"path": "trimmed.txt", "content": "x" * (MAX_WRITE_CHARS + 1)}
    )

    assert "trimmed.txt" in result
    assert (workspace / "trimmed.txt").read_text(encoding="utf-8") == "x" * MAX_WRITE_CHARS
    assert '"event": "tool_content_truncated"' in capsys.readouterr().out


class AsyncBudget:
    """最小可用预算替身，避免测试依赖 Redis。"""

    def __init__(self, limit: int = 10):
        self.limit = limit
        self.max_steps = limit
        self.current = 0
        self.locked = False

    def consume(self) -> int:
        self.current += 1
        if self.current > self.limit:
            raise BudgetExceeded("budget exhausted")
        return self.current

    def load_history(self) -> list:
        return []

    def save_history(self, messages) -> None:
        pass

    def acquire_lock(self) -> None:
        self.locked = True

    def release_lock(self) -> None:
        self.locked = False


# ---------------------------------------------------------------- 协程分流


@pytest.mark.asyncio
async def test_async_tool_executor_result_reaches_observation():
    """异步执行器必须被 await，不能以 coroutine 对象的形式进入历史。"""
    seen: list[str] = []

    async def llm(messages, _skill=None, _session="", _step=None):
        seen.append(messages[-1]["content"])
        if len(seen) == 1:
            return 'Action: read_file\nAction Input: {"path": "x.txt"}'
        return "Final Answer: done"

    async def tool(name, payload):
        await asyncio.sleep(0)
        return "async-output"

    assert await run_async("async", llm, tool) == "done"
    assert seen[1] == "工具输出: async-output"
    assert "coroutine" not in seen[1]


@pytest.mark.asyncio
async def test_sync_tool_executor_still_supported():
    """同步执行器（现有测试与旧调用方）继续可用。"""

    async def llm(_messages, _skill=None, _session="", _step=None):
        if not ran:
            ran.append(True)
            return 'Action: read_file\nAction Input: {"path": "x.txt"}'
        return "Final Answer: ok"

    ran: list[bool] = []
    assert await run_async("sync", llm, lambda *_: "sync-output") == "ok"


@pytest.mark.asyncio
async def test_awaitable_returned_from_thread_is_awaited():
    """partial / 可调用对象包装的协程不会被漏掉。"""

    class ReturnsCoroutine:
        def __call__(self, _name, _payload):
            return asyncio.sleep(0, result="wrapped")

    result = await agent._run_tool(ReturnsCoroutine(), "read_file", object(), 1.0)
    assert result == "wrapped"


@pytest.mark.asyncio
async def test_async_tool_timeout_is_reported(monkeypatch):
    monkeypatch.setattr(agent, "TOOL_TIMEOUT", 0.01)

    async def llm(messages, _skill=None, _session="", _step=None):
        if messages[-1]["role"] == "user" and "工具" not in messages[-1]["content"]:
            return 'Action: read_file\nAction Input: {"path": "x.txt"}'
        return "Final Answer: timed out"

    async def slow(*_):
        await asyncio.sleep(0.2)

    assert await run_async("timeout", llm, slow) == "timed out"


@pytest.mark.asyncio
async def test_async_tool_error_becomes_observation():
    async def llm(messages, _skill=None, _session="", _step=None):
        if messages[-1]["role"] == "user" and "错误" not in messages[-1]["content"]:
            return 'Action: read_file\nAction Input: {"path": "x.txt"}'
        assert "工具调用错误: boom" in messages[-1]["content"]
        return "Final Answer: handled"

    async def boom(*_):
        raise RuntimeError("boom")

    assert await run_async("error", llm, boom) == "handled"


# ---------------------------------------------------------------- 分派层


@pytest.mark.asyncio
async def test_execute_tool_async_runs_local_tool(workspace):
    result = await tool_dispatch.execute_tool_async(
        "write_file", WriteFileInput(path="note.txt", content="hello")
    )

    assert "note.txt" in result
    assert (workspace / "note.txt").read_text(encoding="utf-8") == "hello"


@pytest.mark.asyncio
async def test_execute_tool_async_rejects_unknown_tool():
    with pytest.raises(ValueError, match="未知工具"):
        await tool_dispatch.execute_tool_async("delete_file", ReadFileInput(path="x.txt"))


def test_local_registry_rejects_mcp_tool(monkeypatch):
    """MCP 工具只在合并视图里出现，同步入口必须给出明确指引。"""
    monkeypatch.setitem(MCP_TOOL_SPECS, "knowledge_search", {"model": ReadFileInput})

    with pytest.raises(ValueError, match="必须通过 execute_tool_async 调用"):
        execute_tool("knowledge_search", ReadFileInput(path="x.txt"))


# ---------------------------------------------------------------- observation


def test_format_observation_keeps_plain_text_shape():
    assert tool_dispatch.format_observation("ok") == "工具输出: ok"
    assert tool_dispatch.format_observation("x" * 10, limit=4) == "工具输出: xxxx\n…(已截断)"


def test_format_observation_serializes_dict_as_json():
    payload = {"status": "success", "answer": "营收 100 万 [S1]", "citations": ["S1"]}

    text = tool_dispatch.format_observation(payload)

    assert text.startswith("工具输出(JSON): ")
    assert json.loads(text.removeprefix("工具输出(JSON): ")) == payload
    assert "\\u" not in text  # 中文不被转义


def test_format_observation_shrinks_evidence_first():
    """超长时先裁剪 evidence 条数与预览，保留可解析的 JSON。"""
    payload = {
        "status": "success",
        "answer": "答" * 2000,
        "evidence": [{"citation_id": f"S{i}", "preview": "证" * 300} for i in range(5)],
    }

    text = tool_dispatch.format_observation(payload, limit=1200)
    body = json.loads(text.removeprefix("工具输出(JSON): "))

    assert body["truncated"] is True
    assert len(body["evidence"]) == 2
    assert len(body["evidence"][0]["preview"]) <= 81
    assert len(body["answer"]) <= 801


def test_format_observation_falls_back_to_skeleton():
    """预算很紧时清空 evidence，只留标量字段，且仍是合法 JSON。"""
    payload = {
        "status": "abstain",
        "route": "abstain",
        "run_id": "run_1",
        "failure_type": "insufficient_coverage",
        "knowledge_base": "contract",
        "answer": "答" * 2000,
        "citations": ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"],
        "message": "当前知识库没有足够证据支持该问题",
        "evidence": [{"citation_id": f"S{i}", "preview": "证" * 300} for i in range(5)],
    }

    text = tool_dispatch.format_observation(payload, limit=300)
    body = json.loads(text.removeprefix("工具输出(JSON): "))

    assert len(text) <= 300 + len("工具输出(JSON): ") + 1
    assert body["truncated"] is True
    assert body["status"] == "abstain"
    assert body["failure_type"] == "insufficient_coverage"
    assert len(body["citations"]) <= 6
    assert "evidence" not in body


def test_format_observation_hard_truncates_when_nothing_fits():
    payload = {"answer": "a" * 500}

    text = tool_dispatch.format_observation(payload, limit=20)

    assert text.endswith("…(已截断)")


def test_system_prompt_lists_knowledge_base_aliases(monkeypatch):
    """提示词必须带上可用知识库，否则模型会对所有问题都用缺省库。"""
    monkeypatch.setattr(
        prompts, "RAG_MCP_KB_ALIASES", "financial_report=财务报告,contract=合同条款"
    )
    monkeypatch.setattr(prompts, "RAG_MCP_DEFAULT_KB", "financial_report")
    prompts.build_system_prompt.cache_clear()
    try:
        prompt = build_system_prompt()
        assert "可用知识库：financial_report（财务报告）、contract（合同条款）" in prompt
        assert "缺省为 financial_report" in prompt
        assert "按问题主题选择最相关的 knowledge_base" in prompt
    finally:
        monkeypatch.undo()
        prompts.build_system_prompt.cache_clear()


# ---------------------------------------------------------------- 知识库工具


def test_knowledge_search_is_registered_as_mcp_spec():
    """MCP 工具只进契约表，不带 func——执行必须走分派层。"""
    spec = MCP_TOOL_SPECS["knowledge_search"]

    assert spec["model"] is KnowledgeSearchInput
    assert "func" not in spec
    assert "knowledge_search" in TOOL_REGISTRY


@pytest.mark.asyncio
async def test_execute_tool_async_routes_to_backend():
    stub = StubKnowledgeBackend(
        {"status": "success", "answer": "营收 100 万 [S1]", "citations": ["S1"]}
    )
    knowledge_backend.set_backend(stub)
    try:
        result = await tool_dispatch.execute_tool_async(
            "knowledge_search",
            KnowledgeSearchInput(question="营收多少", knowledge_base="contract"),
        )
    finally:
        knowledge_backend.set_backend(None)

    assert result["status"] == "success"
    assert stub.calls == [("营收多少", "contract")]


@pytest.mark.asyncio
async def test_disabled_backend_returns_disabled_status():
    knowledge_backend.set_backend(None)

    result = await tool_dispatch.execute_tool_async(
        "knowledge_search", KnowledgeSearchInput(question="营收多少")
    )

    assert result["status"] == "disabled"
    assert result["answer"] is None


@pytest.mark.asyncio
async def test_knowledge_result_reaches_observation_as_json():
    """端到端（不启子进程）：工具返回 dict → observation 是合法 JSON 且保留引用。"""
    stub = StubKnowledgeBackend(
        {
            "status": "success",
            "route": "success",
            "answer": "2025年第三季度营业收入为100万元。 [S1]",
            "citations": ["S1"],
            "run_id": "run_1",
        }
    )
    knowledge_backend.set_backend(stub)
    seen: list[str] = []

    async def llm(messages, _skill=None, _session="", _step=None):
        seen.append(messages[-1]["content"])
        if len(seen) == 1:
            return 'Action: knowledge_search\nAction Input: {"question": "2025Q3 营收是多少"}'
        return "Final Answer: 营收 100 万元 [S1]"

    try:
        assert await run_async("kb", llm, tool_dispatch.execute_tool_async) == "营收 100 万元 [S1]"
    finally:
        knowledge_backend.set_backend(None)

    body = json.loads(seen[1].removeprefix("工具输出(JSON): "))
    assert body["status"] == "success"
    assert body["citations"] == ["S1"]
    assert body["run_id"] == "run_1"


# ---------------------------------------------------------------- 提示词


def test_system_prompt_lists_registered_tools():
    prompt = build_system_prompt()

    assert "read_file" in prompt and "write_file" in prompt
    assert "输入：path（必填）" in prompt
    assert "knowledge_search" in prompt
    assert "知识库规则" in prompt


def test_system_prompt_omits_knowledge_rules_without_mcp_tool(monkeypatch):
    """注册表里没有 MCP 工具时，不该教模型调用不存在的能力。"""
    monkeypatch.setattr(prompts, "TOOL_REGISTRY", dict(LOCAL_TOOL_REGISTRY))
    monkeypatch.setattr(prompts, "MCP_TOOL_SPECS", {})
    prompts.build_system_prompt.cache_clear()
    try:
        prompt = build_system_prompt()
        assert "知识库规则" not in prompt
        assert "knowledge_search" not in prompt
    finally:
        monkeypatch.undo()
        prompts.build_system_prompt.cache_clear()


def test_system_prompt_keeps_single_braces_in_format_example():
    """模板用的是 str.replace，不是 str.format，双花括号会原样泄漏给模型。"""
    prompt = build_system_prompt()

    assert 'Action Input: {"键": "值"}' in prompt
    assert "{{" not in prompt and "}}" not in prompt


def test_system_prompt_adds_knowledge_rules_when_mcp_tool_registered(monkeypatch):
    monkeypatch.setitem(
        MCP_TOOL_SPECS,
        "knowledge_search",
        {"model": ReadFileInput, "description": "查询知识库", "input_schema": {}},
    )
    # 注册表按需变化，缓存必须失效后重新生成
    prompts.build_system_prompt.cache_clear()
    try:
        prompt = build_system_prompt()
        assert "knowledge_search" in prompt
        assert "知识库规则" in prompt
        assert "[S1]" in prompt
    finally:
        prompts.build_system_prompt.cache_clear()


# ---------------------------------------------------------------- 辅助


async def run_async(task: str, llm, tool_executor) -> str:
    """用替身预算运行一个任务，避免依赖 Redis。"""
    return await agent.run_agent(
        task,
        "s",
        max_steps=4,
        llm_call=llm,
        tool_executor=tool_executor,
        budget=AsyncBudget(),
    )


class _Recorder:
    """记录每次 LLM 调用看到的 messages，并按 ReAct 格式返回最终答案。"""

    def __init__(self):
        self.calls: list[list[str]] = []

    async def __call__(self, messages, tools, session_id, step):
        self.calls.append([str(m.get("content", "")) for m in messages])
        return "Thought: 直接回答\nFinal Answer: ok"


def run_turn(task: str, session_id: str, recorder: _Recorder, max_steps: int = 3) -> str:
    budget = StepBudget(session_id, max_steps)
    return asyncio.run(
        run_agent(task, session_id, llm_call=recorder, budget=budget, max_steps=max_steps)
    )


def test_second_turn_question_reaches_the_model():
    recorder = _Recorder()
    run_turn("2025年第三季度营业收入是多少", "mt-second-turn", recorder)
    run_turn("那净利润呢", "mt-second-turn", recorder)

    last_messages = recorder.calls[-1]
    assert "那净利润呢" in last_messages, "本轮问题没有进入上下文，多轮对话会答非所问"
    # 上一轮也要在，否则模型无法把"那净利润呢"接上"营业收入"
    assert any("营业收入" in message for message in last_messages)


def test_each_turn_appends_its_own_question_in_order():
    recorder = _Recorder()
    session = "mt-three-turns"
    run_turn("第一问：营业收入", session, recorder)
    run_turn("第二问：净利润", session, recorder)
    run_turn("第三问：毛利率", session, recorder)

    final = recorder.calls[-1]
    assert (
        final.index("第一问：营业收入")
        < final.index("第二问：净利润")
        < final.index("第三问：毛利率")
    )
    # 每轮只追加一次，不能越滚越多
    assert final.count("第三问：毛利率") == 1


def test_history_is_persisted_even_if_the_run_fails():
    """第一轮就失败时，用户的问题也应留在历史里（否则恢复后上下文断片）。"""

    async def failing_llm(messages, tools, session_id, step):
        raise RuntimeError("boom")

    budget = StepBudget("mt-failure", 1)
    with pytest.raises(MaxStepsExceeded):
        asyncio.run(run_agent("会失败的问题", "mt-failure", llm_call=failing_llm, budget=budget))

    history = StepBudget("mt-failure", 1).load_history()
    assert any("会失败的问题" in str(message.get("content", "")) for message in history)


def test_prompt_tells_the_model_to_rewrite_follow_up_questions():
    prompt = build_system_prompt()
    assert "追问改写" in prompt
    # 规则要能真的指导模型产出独立问题，而不只是说一句"注意上下文"
    assert "knowledge_search" in prompt


SYSTEM_PROMPT = "SYS-PROMPT：你是 ReAct Agent，必须按 Thought/Action 格式输出"


def conversation(turns: int = 6) -> list[dict]:
    """构造 system + 多轮问答的真实形状（不是清一色 user 消息）。"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for index in range(turns):
        messages.append({"role": "user", "content": f"问题{index}：" + "x" * 300})
        messages.append(
            {"role": "assistant", "content": f"Thought: 检索\nFinal Answer: 答案{index} [S1]"}
        )
    return messages


_CALLS: dict[str, str] = {}


async def _summary_llm(messages, skill_prompt, session_id="", step=None):
    _CALLS["prompt"] = messages[-1]["content"]
    _CALLS["skill"] = skill_prompt or ""
    return "1. 用户目标：查财务数据\n2. 已确认：营业收入 100 万元 [S1]"


def test_compression_trigger_logic():
    assert should_compress([{"role": "user", "content": "x" * 5000}] * 8, 10)
    assert not should_compress([{"role": "user", "content": "short"}], 10)


@pytest.mark.asyncio
async def test_compressed_structure_keeps_system_prompt_in_place():
    """回归：早期调用方把 task 传给了 system_msg，压缩后系统提示词变成 user 消息。"""
    source = conversation()
    result = await compress_conversation(
        source, _summary_llm, system_msg=SYSTEM_PROMPT, keep_recent=4
    )

    assert result[0] == {"role": "system", "content": SYSTEM_PROMPT}
    # 系统提示词绝不能作为普通消息出现在其它位置
    assert all(m.get("content") != SYSTEM_PROMPT for m in result[1:])
    assert result[2]["role"] == "assistant"
    assert result[2]["content"].startswith("Summary of earlier conversation:")
    assert all(set(m) == {"role", "content"} for m in result)


@pytest.mark.asyncio
async def test_initial_task_is_preserved_as_user_message():
    source = conversation()
    result = await compress_conversation(
        source, _summary_llm, system_msg=SYSTEM_PROMPT, keep_recent=4
    )

    assert result[1]["role"] == "user"
    # 第一条用户提问要原样保留，否则模型会忘记最初要解决什么
    assert result[1]["content"].startswith("问题0：")


@pytest.mark.asyncio
async def test_summary_prompt_asks_to_keep_citations_and_numbers():
    await compress_conversation(
        conversation(), _summary_llm, system_msg=SYSTEM_PROMPT, keep_recent=4
    )

    prompt = _CALLS["prompt"]
    assert "引用编号" in prompt
    assert "[S1]" in prompt  # 提示里要给出示例，模型才会照做
    assert "已确认的结论" in prompt
    assert "对话历史：" in prompt


@pytest.mark.asyncio
async def test_recent_window_is_aligned_to_a_user_turn():
    """窗口按条数硬切会从 assistant 开始，模型会读到没有提问的半句结论。"""
    source = conversation()
    # keep_recent=3 时原始窗口是 [assistant, user, assistant]
    result = await compress_conversation(
        source, _summary_llm, system_msg=SYSTEM_PROMPT, keep_recent=3
    )

    kept = result[3:]
    assert kept, "应当保留最近的问答"
    assert kept[0]["role"] == "user"


@pytest.mark.asyncio
async def test_summary_character_limit():
    async def long_llm(messages, skill_prompt, session_id="", step=None):
        return "s" * 5000

    result = await compress_conversation(
        conversation(), long_llm, system_msg=SYSTEM_PROMPT, keep_recent=4
    )
    summary = result[2]["content"].split("Summary of earlier conversation:\n", 1)[1]
    assert len(summary) == SUMMARY_MAX_CHARS


@pytest.mark.asyncio
async def test_summary_failure_degrades_to_original():
    async def broken_llm(messages, skill_prompt, session_id="", step=None):
        raise RuntimeError("down")

    source = conversation()
    assert await compress_conversation(source, broken_llm, system_msg=SYSTEM_PROMPT) is source


@pytest.mark.asyncio
async def test_nothing_to_condense_returns_original():
    """消息已经很少时不应调用 LLM，也不应改变结构。"""

    async def should_not_be_called(messages, skill_prompt, session_id="", step=None):
        raise AssertionError("不该触发摘要调用")

    source = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "问题"},
        {"role": "assistant", "content": "答案"},
    ]
    assert (
        await compress_conversation(source, should_not_be_called, system_msg=SYSTEM_PROMPT)
        is source
    )


@pytest.mark.asyncio
async def test_compression_is_throttled_within_one_run(monkeypatch):
    """压缩会调一次 LLM（花钱）。刚压过、消息没长多少时不应重复压缩。

    实测过：一次问答（3 步）触发了 3 次压缩，成本里近一半是重复的摘要费。
    """
    from text_react_agent import agent as agent_module
    from text_react_agent.budget import StepBudget

    monkeypatch.setattr(agent_module, "CONTEXT_TOKEN_LIMIT", 200)
    calls = {"n": 0}

    async def counting_llm(messages, skill_prompt, session_id="", step=None):
        calls["n"] += 1
        return "结构化摘要"

    async def emit(event, data):
        return None

    manager = agent_module.HistoryManager(
        StepBudget("throttle", 10), "初始任务", emit, counting_llm, "throttle"
    )
    history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "初始任务"},
    ] + [{"role": "assistant", "content": "x" * 400} for _ in range(10)]

    compressed = await manager.save(history)
    assert calls["n"] == 1, "超限时应压缩一次"

    # 只多一条（一步 observation）：跳过，避免重复付费
    slightly_longer = await manager.save([*compressed, {"role": "user", "content": "y" * 400}])
    assert calls["n"] == 1

    # 多两条：允许再压缩，否则上下文会一直涨
    await manager.save(
        [
            *slightly_longer,
            {"role": "user", "content": "z" * 400},
            {"role": "assistant", "content": "w" * 400},
        ]
    )
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_compression_event_reports_what_was_condensed(monkeypatch):
    from text_react_agent import agent as agent_module
    from text_react_agent.budget import StepBudget

    monkeypatch.setattr(agent_module, "CONTEXT_TOKEN_LIMIT", 200)
    events: list[tuple[str, dict]] = []

    async def llm(messages, skill_prompt, session_id="", step=None):
        return "摘要"

    async def emit(event, data):
        events.append((event, data))

    manager = agent_module.HistoryManager(
        StepBudget("condense-event", 10), "初始任务", emit, llm, "condense-event"
    )
    history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "初始任务"},
    ] + [{"role": "assistant", "content": "x" * 400} for _ in range(10)]
    await manager.save(history)

    payload = next(data for event, data in events if event == "context_compressed")
    assert payload["before"] > payload["after"]


def test_env_example_template_is_readable_by_file_tools(tmp_path, monkeypatch):
    from text_react_agent import tools
    from text_react_agent.config import ALLOWED_SUFFIXES

    assert ".example" in ALLOWED_SUFFIXES
    workspace = tmp_path.resolve()
    monkeypatch.setattr(tools, "WORK_SPACE", workspace)
    (workspace / "sample.env.example").write_text("KEY=", encoding="utf-8")
    assert tools.safe_path("sample.env.example") == workspace / "sample.env.example"


def test_file_tool_suffixes_are_subset_of_ingest_formats():
    """文件工具默认后缀必须是导入格式的子集，钉住两份白名单的关系。"""
    from evidence_reflective_rag.documents import SUPPORTED_DOC_SUFFIXES

    from text_react_agent.defaults import DEFAULT_ALLOWED_SUFFIXES

    allowed = frozenset(DEFAULT_ALLOWED_SUFFIXES.split(","))
    assert allowed <= SUPPORTED_DOC_SUFFIXES, (
        f"文件工具后缀超出导入白名单：{sorted(allowed - SUPPORTED_DOC_SUFFIXES)}"
    )
    # 反向不成立：二进制 / 标记格式只导入，不交给文件工具读写。
    assert {".pdf", ".docx", ".html"} <= SUPPORTED_DOC_SUFFIXES - allowed


class StubKnowledgeBackend:
    """测试替身：按顺序返回预置结果，或抛出预置异常（仅测试用，不进驻生产模块）。"""

    def __init__(self, responses, *, delay: float = 0.0) -> None:
        if isinstance(responses, (dict, Exception)):
            responses = [responses]
        self._responses = list(responses)
        self._delay = delay
        self.calls: list[tuple[str, str | None]] = []
        self.closed = False

    async def search(self, question: str, knowledge_base: str | None = None):
        self.calls.append((question, knowledge_base))
        if self._delay:
            await asyncio.sleep(self._delay)
        index = min(len(self.calls) - 1, len(self._responses) - 1)
        response = self._responses[index]
        if isinstance(response, Exception):
            raise response
        return response

    async def aclose(self) -> None:
        self.closed = True
