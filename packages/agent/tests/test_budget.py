"""会话预算与锁：Redis 与进程内两种实现共用同一套契约。

用 FakeRedis 覆盖原子计数、TTL、锁竞争，避免测试依赖真实 Redis；
真实 Redis 的用例由 RAG_INTEGRATION 之类的开关单独控制。
"""

import pytest

from text_react_agent.budget import (
    BudgetExceeded,
    LocalBudget,
    RedisBudget,
    SessionBusyError,
    StepBudget,
)


@pytest.fixture(autouse=True)
def lock_force_redis_backend(monkeypatch):
    """本文件专测 Redis 后端的锁；内存后端见 test_memory_budget.py。"""
    monkeypatch.setenv("SESSION_BACKEND", "redis")


class FakeLock:
    def __init__(self, available):
        self.available = available
        self.released = False

    def acquire(self, **_kwargs):
        return self.available

    def release(self):
        self.released = True


class LockFakeRedis:
    def __init__(self, available=True):
        self.lock_instance = FakeLock(available)

    def lock(self, *_args, **kwargs):
        self.lock_kwargs = kwargs
        return self.lock_instance


def make_budget(monkeypatch, available=True):
    fake = LockFakeRedis(available)
    monkeypatch.setattr("text_react_agent.budget.redis.from_url", lambda *_args, **_kwargs: fake)
    return StepBudget("locked-session", 2), fake


def test_acquire_and_release_lock(monkeypatch):
    budget, fake = make_budget(monkeypatch)

    budget.acquire_lock()
    budget.release_lock()

    assert fake.lock_instance.released is True
    assert fake.lock_kwargs["thread_local"] is False
    assert budget._lock is None


def test_lock_conflict_raises_session_busy_error(monkeypatch):
    budget, _ = make_budget(monkeypatch, available=False)

    with pytest.raises(SessionBusyError):
        budget.acquire_lock()


@pytest.fixture(autouse=True)
def _force_redis_backend(monkeypatch):
    """本文件专测 Redis 后端；内存后端见 test_memory_budget.py。"""
    monkeypatch.setenv("SESSION_BACKEND", "redis")


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.expirations = {}

    def incr(self, key):
        self.values[key] = self.values.get(key, 0) + 1
        return self.values[key]

    def expire(self, key, seconds):
        self.expirations[key] = seconds

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value, ex):
        self.values[key] = value
        self.expirations[key] = ex

    def delete(self, *keys):
        for key in keys:
            self.values.pop(key, None)
            self.expirations.pop(key, None)


def test_local_budget_blocks_after_limit():
    budget = LocalBudget(2)

    assert [budget.consume(), budget.consume()] == [1, 2]
    with pytest.raises(BudgetExceeded):
        budget.consume()


def test_redis_budget_sets_ttl_and_shares_session(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr("text_react_agent.budget.redis.from_url", lambda *args, **kwargs: fake)
    first, second = RedisBudget("shared", 2), RedisBudget("shared", 2)

    assert first.consume() == 1
    assert second.consume() == 2
    assert fake.expirations["agent:budget:shared"] == 3600
    with pytest.raises(BudgetExceeded):
        first.consume()


def test_step_budget_stops_before_second_redis_write(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr("text_react_agent.budget.redis.from_url", lambda *args, **kwargs: fake)
    budget = StepBudget("local", 1)

    assert budget.consume() == 1
    with pytest.raises(BudgetExceeded):
        budget.consume()
    assert fake.values["agent:budget:local"] == 1


def test_history_serialization_and_clear(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr("text_react_agent.budget.redis.from_url", lambda *args, **kwargs: fake)
    budget = StepBudget("history", 2)

    budget.save_history([{"role": "user", "content": "hello", "ignored": True}])

    assert budget.load_history() == [{"role": "user", "content": "hello"}]
    assert fake.expirations[budget.history_key] == budget.redis.TTL_SECONDS
    budget.consume()
    budget.clear()
    assert budget.local.current == 0
    assert fake.values == {}
