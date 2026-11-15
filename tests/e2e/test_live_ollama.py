"""真实 Ollama 冒烟（``live``）：CI 默认跳过，本机启动服务后执行。

与 fake 端口测试互补：验证 1024 维真实嵌入写入动态分表、受约束 JSON 生成、
门控阈值与四阶段校验在真实模型下仍能给出带引用的答案。
"""

from __future__ import annotations

import httpx
import pytest

from tests.conftest import SAMPLE_DOCUMENT
from tests.support import make_settings
from youju.adapters.models import build_models
from youju.adapters.parsers import BuiltinParser
from youju.domain.pipeline import Dependencies, IngestionPipeline, QAPipeline

pytestmark = pytest.mark.live

OLLAMA_URL = "http://127.0.0.1:11434"
REQUIRED_MODELS = {"qwen3-embedding:0.6b", "qwen3:4b"}


async def test_real_ollama_answer_is_grounded(store, cache, tenant, kb_id):
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(f"{OLLAMA_URL}/api/tags")
            available = {item["name"] for item in response.json()["models"]}
    except (httpx.HTTPError, KeyError, ValueError) as error:
        pytest.skip(f"Ollama 未就绪，跳过 live 冒烟：{error}")
    if not REQUIRED_MODELS.issubset(available):
        pytest.skip(f"缺少模型：{sorted(REQUIRED_MODELS - available)}")

    settings = make_settings(
        model_backend="ollama",
        ollama_base_url=OLLAMA_URL,
        embedding_model="qwen3-embedding:0.6b",
        chat_model="qwen3:4b",
        model_timeout_seconds=240,
        evidence_min_score=0.15,
        evidence_min_margin=0.03,
        child_target_chars=160,
        parent_target_chars=300,
        chunk_overlap_chars=0,
        retrieve_top_k=8,
    )
    deps = Dependencies(
        settings=settings,
        store=store,
        models=build_models(settings),
        cache=cache,
        parser=BuiltinParser(),
    )
    try:
        ingested = await IngestionPipeline(deps).ingest(
            tenant.context, kb_id, "report.md", SAMPLE_DOCUMENT.encode()
        )
        assert ingested["mode"] == "rebuild"

        result = await QAPipeline(deps).answer(
            tenant.context,
            "2025 年第三季度营业收入是多少？",
            kb_id,
            trace_id="live-ollama-1",
        )
        assert result.status == "success"
        assert result.answer and "[S1]" in result.answer
        assert "100" in result.answer
        assert result.evidence[0].source.document_id == ingested["document_id"]
    finally:
        await deps.models.aclose()
