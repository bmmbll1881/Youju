"""单元测试：类型化配置与生产 fail-fast 校验。"""

from __future__ import annotations

import pytest

from tests.support import make_settings
from youju.config import Settings, production_problems
from youju.domain.pipeline import answer_fingerprint

pytestmark = pytest.mark.unit


def test_lexical_overlap_default_and_environment(monkeypatch):
    monkeypatch.delenv("YOUJU_EVIDENCE_LEXICAL_MIN_OVERLAP", raising=False)
    assert Settings(_env_file=None).evidence_lexical_min_overlap == 0.60
    monkeypatch.setenv("YOUJU_EVIDENCE_LEXICAL_MIN_OVERLAP", "0.75")
    assert Settings(_env_file=None).evidence_lexical_min_overlap == 0.75
    assert make_settings().evidence_lexical_min_overlap == 0.0


def test_lexical_threshold_changes_answer_fingerprint():
    assert answer_fingerprint(
        make_settings(evidence_lexical_min_overlap=0.6)
    ) != answer_fingerprint(make_settings(evidence_lexical_min_overlap=0.7))


def test_hnsw_ef_search_changes_answer_fingerprint():
    assert answer_fingerprint(make_settings(hnsw_ef_search=0)) != answer_fingerprint(
        make_settings(hnsw_ef_search=200)
    )


def test_rerank_backend_and_model_change_answer_fingerprint():
    base = answer_fingerprint(make_settings())
    dashscope_v2 = answer_fingerprint(
        make_settings(rerank_backend="dashscope", rerank_model="gte-rerank-v2")
    )
    dashscope_other = answer_fingerprint(
        make_settings(rerank_backend="dashscope", rerank_model="gte-rerank")
    )
    assert base != dashscope_v2
    assert dashscope_v2 != dashscope_other
    assert answer_fingerprint(
        make_settings(
            rerank_backend="dashscope",
            rerank_model="gte-rerank-v2",
            openai_api_key="key-a",
        )
    ) != answer_fingerprint(
        make_settings(
            rerank_backend="dashscope",
            rerank_model="gte-rerank-v2",
            openai_api_key="key-b",
        )
    )


def test_cors_origins_are_trimmed_and_deduplicated_by_input():
    settings = make_settings(cors_allow_origins="https://a.example, https://b.example ,")
    assert settings.cors_origins == ("https://a.example", "https://b.example")


def test_production_problems_lists_all_known_risks():
    settings = make_settings(
        environment="production",
        cors_allow_origins="*",
        bootstrap_api_key=None,
        model_backend="ollama",
    )
    problems = production_problems(settings)
    joined = "\n".join(problems)
    assert "YOUJU_BOOTSTRAP_API_KEY" in joined
    assert "通配" in joined
    assert "ollama" in joined
    assert "本机" in joined


def test_production_config_passes_when_fully_configured():
    settings = make_settings(
        environment="production",
        cors_allow_origins="https://kb.example",
        bootstrap_api_key="real-secret",
        model_backend="openai-compatible",
        openai_base_url="https://gateway.internal/v1",
        openai_api_key="real-key",
        database_url="postgresql+asyncpg://youju@db.internal:5432/youju",
    )
    # database_url 有 validation_alias，make_settings 会注入本机地址；这里直接替换字段值
    settings.database_url = "postgresql+asyncpg://youju@db.internal:5432/youju"
    assert production_problems(settings) == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bootstrap_api_key", None),
        ("cors_allow_origins", "*"),
        ("model_backend", "ollama"),
    ],
)
def test_each_production_guard_independently_blocks(field: str, value):
    settings = make_settings(
        environment="production",
        cors_allow_origins="https://kb.example",
        bootstrap_api_key="real-secret",
        model_backend="openai-compatible",
        openai_api_key="real-key",
    )
    settings.database_url = "postgresql+asyncpg://youju@db.internal:5432/youju"
    setattr(settings, field, value)
    assert production_problems(settings), f"{field} 应当被生产校验拦下"
