"""可重复的三幕演示：真实 PG/Redis + 确定性模型端口，不宣称真实模型效果。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from tests.e2e.test_document_lifecycle import QUESTION, V1, V2
from tests.e2e.test_incomplete_answer import GROWTH_QUESTION, TWO_FACTS
from tests.support import FakeEmbedding, ScriptedChat, make_dependencies, make_settings, unique
from youju.adapters.postgres import PostgresStore
from youju.adapters.redis_cache import RedisCache
from youju.domain.pipeline import IngestionPipeline, QAPipeline
from youju.ports import UpstreamError


async def demonstrate() -> dict:
    settings = make_settings(cache_ttl_seconds=300)
    store, cache = PostgresStore(settings), RedisCache(settings)
    deps = make_dependencies(settings, store=store, cache=cache)
    broken = make_dependencies(
        settings, store=store, cache=cache, embedding=FakeEmbedding(16, fail=True)
    )
    incomplete = make_dependencies(
        settings, store=store, cache=cache, chat=ScriptedChat(lambda *_: TWO_FACTS)
    )
    try:
        tenant = await store.bootstrap(unique("demo"), unique("demo-key"))
        kb = await store.create_knowledge_base(tenant, unique("release-demo"))
        first = await IngestionPipeline(deps).ingest(tenant, kb, "report.md", V1.encode())
        qa = QAPipeline(deps)
        normal = await qa.answer(tenant, QUESTION, kb, trace_id="demo-normal")
        assert normal.status == "success" and "100" in (normal.answer or "")
        cached = await qa.answer(tenant, QUESTION, kb, trace_id="demo-cache")
        assert cached.usage.get("cache") == "hit" and cached.run_id != normal.run_id

        # 使用单独知识库；保证错误是完整度拦截，而非缺少第二期证据。
        rejection_kb = await store.create_knowledge_base(tenant, unique("rejection-demo"))
        corpus = V1 + "\n2025 年第二季度营业收入为 90 万元。\n"
        await IngestionPipeline(deps).ingest(tenant, rejection_kb, "report.md", corpus.encode())
        rejected = await QAPipeline(incomplete).answer(
            tenant, GROWTH_QUESTION, rejection_kb, trace_id="demo-incomplete"
        )
        assert rejected.failure_type == "incomplete_answer" and rejected.answer is None

        token = await store.cache_token(tenant, kb)
        try:
            await IngestionPipeline(broken).ingest(tenant, kb, "report.md", V2.encode())
        except UpstreamError as error:
            update_error = str(error)
        else:
            raise AssertionError("故障注入未生效")
        assert await store.cache_token(tenant, kb) == token
        # 新问题避开已预热的缓存，证明旧索引仍能检索生成。
        surviving = await qa.answer(tenant, QUESTION + " 请根据原文回答。", kb)
        assert surviving.status == "success" and "100" in (surviving.answer or "")
        assert surviving.usage.get("cache") != "hit"
        ready = await store.list_documents(tenant, kb)
        assert [str(row["id"]) for row in ready] == [first["document_id"]]
        original = await store.get_document_bytes(tenant, first["content_sha256"])
        assert hashlib.sha256(original).hexdigest() == first["content_sha256"]
        replay = await store.get_run(tenant, normal.run_id)
        assert replay is not None
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "working_tree_diff_sha256": hashlib.sha256(
                subprocess.check_output(["git", "diff", "HEAD", "--", "src", "tests", "scripts"])
            ).hexdigest(),
            "mode": "deterministic model ports; real PostgreSQL/pgvector and Redis",
            "normal": asdict(normal),
            "cache_hit": asdict(cached),
            "intercepted": asdict(rejected),
            "failed_update": {"error": update_error, "token_unchanged": True},
            "old_version_uncached_answer": asdict(surviving),
            "historical_original_sha256": first["content_sha256"],
            "run_replay_verified": True,
        }
    finally:
        await deps.models.aclose()
        await broken.models.aclose()
        await incomplete.models.aclose()
        await cache.aclose()
        await store.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(demonstrate())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("DEMO_PASSED: normal / incomplete interception / failed update with uncached old answer")
    print(f"Evidence: {args.out}")


if __name__ == "__main__":
    main()
