"""长期记忆模块的验证用例：检索、隔离、更新、过期与两个后端。

覆盖点（对应 ``memory.py`` 的设计声明）：

* 中文二元组分词与 NFKC 归一；
* 会话 / 任务 / 用户三种作用域的**隔离**（同一查询不跨维度串味）；
* ``(scope, owner, key)`` 的 upsert 语义（重复写入覆盖而不增殖）；
* 更新：内容 / 标签 / 重要度 / TTL 重新计时，过期或不存在抛 ``MemoryNotFound``；
* 过期清理：惰性过滤（检索不返回）+ 显式 ``purge_expired`` 物理删除；
* 打分：重要度与时间衰减会改变排序；
* 提示词注入：带边界说明、有字符上限、无命中时原样返回；
* SQLite 后端：跨实例保留、按 key 覆盖、过期清理；
* 与 ``run_agent`` 的集成：注入召回背景、写回结论，且记忆故障不阻断主流程。
"""

from __future__ import annotations

import asyncio

import pytest

from text_react_agent import agent as agent_module
from text_react_agent.errors import MemoryNotFound, MemoryStoreError
from text_react_agent.memory import (
    LongTermMemory,
    MemoryRecord,
    SqliteMemoryStore,
    tokenize,
)


class Clock:
    """可拨的假时钟：避免用 sleep 等真实时间流逝。"""

    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def build_memory(**kwargs) -> tuple[LongTermMemory, Clock]:
    clock = Clock()
    defaults = {
        "ttl_seconds": 3600,
        "recall_top_k": 5,
        "min_score": 0.0,
        "context_max_chars": 400,
        "clock": clock,
    }
    defaults.update(kwargs)
    # 存储与门面共用同一个假时钟，否则「拨表后存储仍按墙钟判过期」会让断言失真。
    return LongTermMemory(SqliteMemoryStore(":memory:", clock=clock), **defaults), clock


# ---------------------------------------------------------------- 分词与记录


def test_tokenize_splits_ascii_and_cjk_bigrams():
    tokens = tokenize("Refund 政策 7 天")
    assert "refund" in tokens and "7" in tokens
    assert "政策" in tokens
    # 中文按二元组切分；单字成词也保留
    assert "退" not in tokens
    assert set(tokenize("退款")) == {"退款"}


def test_tokenize_normalizes_fullwidth_and_case():
    assert tokenize("ＲＥＦＵＮＤ") == ["refund"]


def test_record_expiry_flag():
    record = MemoryRecord(id="1", scope="session", owner_id="s", content="x", expires_at=10.0)
    assert record.is_expired(10.0) is True
    assert record.is_expired(9.999) is False


# ---------------------------------------------------------------- 写入与检索


def test_remember_then_recall_hits_relevant_memory():
    memory, _ = build_memory()
    memory.remember("退款需要在签收后 7 天内申请", session_id="s1", tags=("policy",))
    memory.remember("发票抬头只能改一次", session_id="s1")

    hits = memory.recall("退款多久内可以申请", session_id="s1")

    assert hits, "相关记忆必须被召回"
    assert "7 天" in hits[0].content
    assert hits[0].score > 0
    assert hits[0].matched_terms


def test_recall_isolates_sessions():
    """会话隔离：A 会话写入的记忆在 B 会话里检索不到（内容完全相同也不行）。"""
    memory, _ = build_memory()
    memory.remember("内部折扣价是 6 折", session_id="session-a")

    assert memory.recall("折扣价", session_id="session-a")
    assert memory.recall("折扣价", session_id="session-b") == []


def test_recall_isolates_tasks_and_supports_user_scope():
    memory, _ = build_memory()
    memory.remember("子任务一的中间结论：候选库是 A", session_id="s1", task_id="t1")
    memory.remember("子任务二的中间结论：候选库是 B", session_id="s1", task_id="t2")
    memory.remember("用户偏好：回答尽量短", session_id="s1", user_id="u1", scope="user")

    task_one = [hit.content for hit in memory.recall("候选库", session_id="s1", task_id="t1")]
    assert any("A" in text for text in task_one)
    assert all("B" not in text for text in task_one)

    # 用户级记忆跨任务可见（默认召回范围含 user）
    user_hits = [hit.content for hit in memory.recall("回答风格", session_id="s1", user_id="u1")]
    assert any("回答尽量短" in text for text in user_hits)


def test_recall_respects_tags_filter():
    memory, _ = build_memory()
    memory.remember("灰度发布先切 5% 流量", session_id="s1", tags=("ops",))
    memory.remember("灰度发布需要回滚预案", session_id="s1", tags=("risk",))

    hits = memory.recall("灰度发布", session_id="s1", tags=["ops"])

    assert len(hits) == 1
    assert "5%" in hits[0].content


def test_recall_returns_empty_for_non_matching_query():
    memory, _ = build_memory()
    memory.remember("退款需要在签收后 7 天内申请", session_id="s1")

    assert memory.recall("股票分红税率", session_id="s1", min_score=0.5) == []


def test_upsert_by_key_overwrites_instead_of_duplicating():
    memory, clock = build_memory()
    first = memory.remember("当前候选库：A", session_id="s1", key="selected-kb")
    clock.advance(10)
    second = memory.remember("当前候选库：B", session_id="s1", key="selected-kb")

    assert second.id == first.id, "同一幂等键必须覆盖同一条记录"
    assert second.content.endswith("B")
    assert second.created_at == first.created_at
    assert second.updated_at > first.updated_at
    assert memory.stats()["entries"] == 1


def test_importance_and_recency_change_ranking():
    memory, clock = build_memory(ttl_seconds=0)
    memory.remember("部署窗口是每周三", session_id="s1", importance=0.1, key="low")
    clock.advance(60)
    memory.remember("部署窗口是每周三", session_id="s1", importance=0.9, key="high")

    hits = memory.recall("部署窗口", session_id="s1")
    assert hits[0].record.importance == 0.9

    # 时间衰减：把时钟推到很久以后，两条都衰减，但重要度差仍然主导排序
    clock.advance(30 * 24 * 3600)
    old = memory.recall("部署窗口", session_id="s1", top_k=1)
    assert old[0].record.importance == 0.9


def test_recall_touches_access_statistics():
    memory, clock = build_memory()
    memory.remember("知识库默认库是季度经营数据", session_id="s1")
    clock.advance(5)
    memory.recall("默认库", session_id="s1")

    record = memory.get(memory.recall("默认库", session_id="s1")[0].record.id)
    assert record is not None
    assert record.access_count >= 1
    assert record.last_accessed_at is not None


# ---------------------------------------------------------------- 更新与清理


def test_update_changes_content_tags_and_importance():
    memory, clock = build_memory()
    record = memory.remember("旧结论：退款 3 天", session_id="s1", tags=("draft",))
    clock.advance(10)

    updated = memory.update(record.id, content="新结论：退款 7 天", tags=("final",), importance=0.9)

    assert updated.id == record.id
    assert updated.content == "新结论：退款 7 天"
    assert updated.tags == ("final",)
    assert updated.importance == 0.9
    assert updated.updated_at > record.updated_at


def test_update_retimes_ttl_and_can_clear_expiry():
    memory, clock = build_memory()
    record = memory.remember("临时结论", session_id="s1", ttl_seconds=10)

    clock.advance(5)
    refreshed = memory.update(record.id, ttl_seconds=10)
    assert refreshed.expires_at == pytest.approx(clock.now + 10)

    permanent = memory.update(record.id, ttl_seconds=0)
    assert permanent.expires_at is None


def test_update_missing_or_expired_memory_raises():
    memory, clock = build_memory()
    with pytest.raises(MemoryNotFound):
        memory.update("not-exist", content="x")

    record = memory.remember("会过期的结论", session_id="s1", ttl_seconds=10)
    clock.advance(11)
    with pytest.raises(MemoryNotFound):
        memory.update(record.id, content="y")
    # 过期项在 update 时被顺手删掉
    assert memory.get(record.id) is None


def test_recall_hides_expired_memories_and_purge_removes_them():
    memory, clock = build_memory()
    memory.remember("会过期的记忆", session_id="s1", ttl_seconds=10)
    memory.remember("长期记忆", session_id="s1", ttl_seconds=0)

    clock.advance(11)
    hits = memory.recall("记忆", session_id="s1")
    assert [hit.content for hit in hits] == ["长期记忆"]

    # 内存后端的 entries 包含过期项（惰性删除），purge 后物理消失
    memory.remember("待清理", session_id="s1", ttl_seconds=1)
    clock.advance(2)
    removed = memory.purge_expired()
    assert removed >= 1
    assert memory.stats()["expired"] == 0


def test_forget_and_forget_scope():
    memory, _ = build_memory()
    memory.remember("会话结论一", session_id="s1")
    memory.remember("会话结论二", session_id="s1")
    memory.remember("任务结论", session_id="s1", task_id="t1")

    assert memory.forget_scope(session_id="s1", scope="session") == 2
    remaining = [record.content for record in memory._store.list()]
    assert remaining == ["任务结论"]

    memory_id = memory._store.list()[0].id
    assert memory.forget(memory_id) is True
    assert memory.forget(memory_id) is False


def test_remember_rejects_empty_content_and_missing_owner():
    memory, _ = build_memory()
    with pytest.raises(MemoryStoreError):
        memory.remember("   ", session_id="s1")
    with pytest.raises(MemoryStoreError):
        memory.remember("内容", scope="session")
    with pytest.raises(MemoryStoreError):
        memory.recall("x", scopes=["unknown"])


def test_inmemory_store_evicts_oldest_when_over_capacity():
    store = SqliteMemoryStore(":memory:", max_entries=2)
    memory = LongTermMemory(store, ttl_seconds=0, min_score=0.0)
    memory.remember("第一条", session_id="s1", key="a")
    memory.remember("第二条", session_id="s1", key="b")
    memory.remember("第三条", session_id="s1", key="c")

    contents = [record.content for record in store.list()]
    assert store.stats()["entries"] == 2
    assert "第一条" not in contents


# ---------------------------------------------------------------- 与 Agent 集成


def test_enrich_task_injects_bounded_context():
    memory, _ = build_memory(context_max_chars=60)
    memory.remember("退款需在签收后 7 天内申请，超时需要人工审批", session_id="s1")

    enriched = memory.enrich_task("退款怎么操作", session_id="s1")

    assert enriched.startswith("退款怎么操作")
    assert "[长期记忆]" in enriched
    assert "以当前问题与检索结果为准" in enriched
    # 上限是给「记忆块」的，正文不变
    assert len(enriched) - len("退款怎么操作") <= 60 + 120


def test_enrich_task_without_hits_returns_task_unchanged():
    memory, _ = build_memory()
    assert memory.enrich_task("完全无关的问题", session_id="empty-session") == "完全无关的问题"


def test_record_run_is_idempotent_and_marks_metadata():
    memory, clock = build_memory()
    first = memory.record_run("整理季度报表", "已完成，输出 report.md", session_id="s1")
    clock.advance(1)
    second = memory.record_run("整理季度报表", "已完成，输出 report.md（修订）", session_id="s1")

    assert first.id == second.id
    assert memory.stats()["entries"] == 1
    assert second.metadata["source"] == "run"
    assert "revision" not in second.content
    assert second.content.endswith("（修订）")


def test_run_agent_injects_and_records_memory(monkeypatch):
    """集成点：注入召回背景 + 写回结论；两者都由注入的 memory 对象承担。"""
    calls: dict[str, object] = {}

    class FakeMemory:
        def enrich_task(self, task, *, session_id=None, task_id=None, user_id=None, top_k=None):
            calls["enriched"] = (task, session_id)
            return f"{task}\n\n[长期记忆]历史结论"

        def record_run(self, task, answer, *, session_id, task_id=None, user_id=None, **kwargs):
            calls["recorded"] = (task, answer, session_id)

    async def fake_inner(task, session_id, **kwargs):
        calls["task_seen_by_agent"] = task
        return "最终答案"

    monkeypatch.setattr(agent_module, "_run_agent_inner", fake_inner)

    result = asyncio.run(agent_module.run_agent("整理报表", "s1", memory=FakeMemory(), max_steps=1))

    assert result == "最终答案"
    assert calls["enriched"] == ("整理报表", "s1")
    assert "长期记忆" in str(calls["task_seen_by_agent"])
    assert calls["recorded"] == ("整理报表", "最终答案", "s1")


def test_run_agent_survives_memory_failures(monkeypatch):
    class BrokenMemory:
        def enrich_task(self, *args, **kwargs):
            raise MemoryStoreError("recall down")

        def record_run(self, *args, **kwargs):
            raise MemoryStoreError("write down")

    async def fake_inner(task, session_id, **kwargs):
        return "答案"

    monkeypatch.setattr(agent_module, "_run_agent_inner", fake_inner)

    assert asyncio.run(agent_module.run_agent("任务", "s1", memory=BrokenMemory())) == "答案"


# ---------------------------------------------------------------- SQLite 后端


def test_sqlite_store_persists_across_instances(tmp_path):
    path = tmp_path / "memory.sqlite3"
    first = LongTermMemory(SqliteMemoryStore(path), ttl_seconds=0, min_score=0.0)
    first.remember("跨进程结论：汇率按中间价", session_id="s1", tags=("finance",))
    first.close()

    second = LongTermMemory(SqliteMemoryStore(path), ttl_seconds=0, min_score=0.0)
    hits = second.recall("汇率", session_id="s1")
    assert [hit.content for hit in hits] == ["跨进程结论：汇率按中间价"]
    assert hits[0].record.tags == ("finance",)
    second.close()


def test_sqlite_store_upsert_and_purge(tmp_path):
    clock = Clock()
    store = SqliteMemoryStore(tmp_path / "memory.sqlite3", clock=clock)
    memory = LongTermMemory(store, ttl_seconds=0, min_score=0.0, clock=clock)

    first = memory.remember("结论 A", session_id="s1", key="k")
    second = memory.remember("结论 B", session_id="s1", key="k")
    assert first.id == second.id
    assert store.stats()["entries"] == 1

    memory.remember("临时", session_id="s1", ttl_seconds=1, key="tmp")
    clock.advance(5)
    assert store.purge_expired(clock.now) == 1
    assert store.stats()["expired"] == 0
    store.close()


def test_long_term_memory_builds_sqlite_backend_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_BACKEND", "sqlite")
    monkeypatch.setenv("MEMORY_SQLITE_PATH", str(tmp_path / "from-env.sqlite3"))

    memory = LongTermMemory()
    memory.remember("环境变量选择后端", session_id="s1")

    assert isinstance(memory._store, SqliteMemoryStore)
    assert memory.recall("后端", session_id="s1")
    memory.close()


def test_unknown_backend_raises(monkeypatch):
    monkeypatch.setenv("MEMORY_BACKEND", "postgres")
    with pytest.raises(MemoryStoreError):
        LongTermMemory()
