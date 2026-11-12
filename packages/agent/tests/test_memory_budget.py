"""进程内内存后端的测试：这是个人单机使用的默认路径（免 Redis）。"""

import pytest

from text_react_agent.budget import BudgetExceeded, MemoryBudget, SessionBusyError, StepBudget


@pytest.fixture(autouse=True)
def _memory_backend(monkeypatch):
    monkeypatch.setenv("SESSION_BACKEND", "memory")


def test_step_budget_defaults_to_memory(monkeypatch):
    monkeypatch.delenv("SESSION_BACKEND", raising=False)
    budget = StepBudget("mem-default", 3)
    assert budget.backend == "memory"
    assert budget.consume() == 1
    budget.clear()


def test_memory_budget_shares_count_across_instances():
    first, second = MemoryBudget("mem-shared", 2), MemoryBudget("mem-shared", 2)
    try:
        assert first.consume() == 1
        assert second.consume() == 2
        with pytest.raises(BudgetExceeded):
            first.consume()
    finally:
        first.redis_client.delete(first.key)


def test_memory_history_roundtrip_and_clear():
    budget = StepBudget("mem-history", 2)
    budget.save_history([{"role": "user", "content": "你好", "ignored": True}])
    assert budget.load_history() == [{"role": "user", "content": "你好"}]
    budget.clear()
    assert budget.load_history() == []


def test_memory_lock_conflict_raises_session_busy():
    first, second = StepBudget("mem-lock", 2), StepBudget("mem-lock", 2)
    first.acquire_lock()
    try:
        with pytest.raises(SessionBusyError):
            # 极小正数：立刻拿不到锁即返回 False，避免真的等待。
            second.acquire_lock(blocking_timeout=0.01)
    finally:
        first.release_lock()
    assert first._lock is None


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="SESSION_BACKEND"):
        StepBudget("mem-bad", 1, backend="bogus")
