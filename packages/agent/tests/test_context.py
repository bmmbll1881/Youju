"""长会话压缩：结构正确、不丢系统提示词、摘要保留结论与引用。

压缩只在超过 token 阈值时触发，所以以前的问题（system 与任务传反）在短会话里永远看不到——
测试必须直接调 ``compress_conversation`` 才能覆盖。
"""

import pytest

from context import SUMMARY_MAX_CHARS, compress_conversation, should_compress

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
    import agent as agent_module
    from budget import StepBudget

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
    import agent as agent_module
    from budget import StepBudget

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
