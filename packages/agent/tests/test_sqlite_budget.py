"""SQLite 会话后端测试：memory 重启即失，sqlite 应能跨实例/跨进程保留。

用 tmp_path 隔离库文件，避免污染仓库根的 data/。
"""

import pytest

from text_react_agent.budget import BudgetExceeded, SessionBusyError, SqliteBudget, StepBudget


@pytest.fixture
def sqlite_env(monkeypatch, tmp_path):
    db = tmp_path / "sessions.sqlite3"
    monkeypatch.setenv("SESSION_BACKEND", "sqlite")
    monkeypatch.setenv("SESSION_SQLITE_PATH", str(db))
    return db


def test_sqlite_history_persists_across_instances(sqlite_env):
    first = StepBudget("persist", 5, backend="sqlite")
    first.save_history([{"role": "user", "content": "记住我", "ignored": 1}])
    assert first.load_history() == [{"role": "user", "content": "记住我"}]

    # 新实例（模拟重启后新进程）应从同一库文件读回历史
    second = StepBudget("persist", 5, backend="sqlite")
    assert second.load_history() == [{"role": "user", "content": "记住我"}]
    second.clear()


def test_sqlite_budget_shares_and_blocks(sqlite_env):
    first = SqliteBudget("shared", 2, db_path=sqlite_env)
    second = SqliteBudget("shared", 2, db_path=sqlite_env)
    assert first.consume() == 1
    assert second.consume() == 2
    with pytest.raises(BudgetExceeded):
        first.consume()
    first.redis_client.delete(first.key)


def test_sqlite_lock_conflict_raises_session_busy(sqlite_env):
    first, second = (
        StepBudget("lock", 2, backend="sqlite"),
        StepBudget("lock", 2, backend="sqlite"),
    )
    first.acquire_lock()
    try:
        with pytest.raises(SessionBusyError):
            second.acquire_lock(blocking_timeout=0.01)
    finally:
        first.release_lock()
    assert first._lock is None


def test_sqlite_clear_removes_budget_and_history(sqlite_env):
    budget = StepBudget("clear", 3, backend="sqlite")
    budget.consume()
    budget.save_history([{"role": "user", "content": "x"}])
    budget.clear()
    assert budget.load_history() == []
    assert budget.redis.redis_client.get(budget.redis.key) is None


def test_unknown_backend_is_rejected_including_typos():
    with pytest.raises(ValueError, match="SESSION_BACKEND"):
        StepBudget("bad", 1, backend="sqllite")
