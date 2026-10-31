"""多轮对话：本轮问题必须进入上下文，追问规则必须出现在提示词里。

早期 ``HistoryManager.load()`` 在会话已有历史时直接返回旧历史，本轮 task 从未被追加——
多轮场景下模型只看得到上一轮问答，答案与本轮提问无关，而且日志里没有任何异常。
"""

import asyncio

import pytest

from agent import MaxStepsExceeded, run_agent
from budget import StepBudget
from prompts import build_system_prompt


class _Recorder:
    """记录每次 LLM 调用看到的 messages，并按 ReAct 格式返回最终答案。"""

    def __init__(self):
        self.calls: list[list[str]] = []

    async def __call__(self, messages, tools, session_id, step):
        self.calls.append([str(m.get("content", "")) for m in messages])
        return "Thought: 直接回答\nFinal Answer: ok"


def _run(task: str, session_id: str, recorder: _Recorder, max_steps: int = 3) -> str:
    budget = StepBudget(session_id, max_steps)
    return asyncio.run(
        run_agent(task, session_id, llm_call=recorder, budget=budget, max_steps=max_steps)
    )


def test_second_turn_question_reaches_the_model():
    recorder = _Recorder()
    _run("2025年第三季度营业收入是多少", "mt-second-turn", recorder)
    _run("那净利润呢", "mt-second-turn", recorder)

    last_messages = recorder.calls[-1]
    assert "那净利润呢" in last_messages, "本轮问题没有进入上下文，多轮对话会答非所问"
    # 上一轮也要在，否则模型无法把"那净利润呢"接上"营业收入"
    assert any("营业收入" in message for message in last_messages)


def test_each_turn_appends_its_own_question_in_order():
    recorder = _Recorder()
    session = "mt-three-turns"
    _run("第一问：营业收入", session, recorder)
    _run("第二问：净利润", session, recorder)
    _run("第三问：毛利率", session, recorder)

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
