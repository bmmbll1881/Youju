"""测试支撑层：确定性 fake 模型、配置构造、依赖与 TestClient 装配。

设计原则
--------
* **不依赖真实模型服务**：fake 端口只实现 ``EmbeddingProvider`` / ``ChatProvider``
  Protocol，向量由文本 bigram 哈希生成，问题与证据共享词元时相似度高，链路上仍是
  真实的 PG+pgvector 混合检索、RLS、门控与五阶段校验。
* **真实外部依赖**：PG / Redis 用本机或 CI services 的实例，适配器契约不做内存替身。
* **跨事件循环隔离**：``TestClient`` 在独立 loop 里运行，lifespan 内重新装配依赖，
  避免 asyncpg 连接池跨 loop 复用（联调探针验证过的坑）。
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import uuid
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

import httpx
from fastapi.testclient import TestClient

from youju.adapters.models import ModelBundle, ModelError
from youju.adapters.parsers import BuiltinParser, chunk_blocks
from youju.adapters.postgres import PostgresStore
from youju.adapters.redis_cache import RedisCache
from youju.api.app import app
from youju.config import Settings
from youju.domain.pipeline import Dependencies
from youju.ports import ChunkDraft, QuerySpec, SearchOptions, TenantContext

TEST_DSN = os.getenv(
    "YOUJU_TEST_DATABASE_URL",
    "postgresql+asyncpg://youju_app:youju@127.0.0.1:55432/youju",
)
TEST_REDIS_URL = os.getenv("YOUJU_TEST_REDIS_URL", "redis://127.0.0.1:56379/0")

# 适配器契约共用的两篇小语料：一篇两指标，一篇两期数据。
DOC_A = "# 甲文档\n\n2025 年第三季度营业收入为 100 万元。\n2025 年第三季度毛利率为 35%。\n"
DOC_B = "# 乙文档\n\n2025 年第四季度营业收入为 120 万元。\n2025 年第四季度净利润为 22 万元。\n"

# fake 模型下的门控阈值按 fake 向量分布标定：0 分复用「确定有证据」的路径，
# 需要验证拒答时显式把 min_score 调高（见 E2E 用例）。
TEST_OVERRIDES: dict[str, Any] = {
    "environment": "dev",
    "model_backend": "ollama",  # 仅占位；dependencies 里注入的是 fake 端口
    "embedding_dimensions": 0,
    "chunk_overlap_chars": 0,
    # 父子检索是默认行为，测试里用小窗口把它跑起来（192 字的父块 / 64 字的子块）
    "child_target_chars": 64,
    "parent_target_chars": 192,
    "retrieve_top_k": 5,
    "retrieve_candidates": 20,
    "evidence_min_score": 0.0,
    "evidence_lexical_min_overlap": 0.0,
    "evidence_min_margin": 0.0,
    "verifier_coverage_threshold": 0.50,
    "derived_tolerance": 0.02,
    "rate_limit_per_minute": 1000,
    "cache_ttl_seconds": 30,
    "max_upload_bytes": 20_971_520,
}


def make_settings(**overrides: Any) -> Settings:
    """构造测试配置；DATABASE_URL / REDIS_URL 有 validation_alias，必须走环境变量。

    这里**显式拒绝未知配置项**：生产配置是 ``extra="ignore"``（允许 .env 里混入无关变量），
    但测试里写错字段名会静默失效——曾经写成 ``overlap_chars=0`` 而实际仍在用默认重叠，
    结果「切块参数」被测了个寂寞。
    """
    unknown = set(overrides) - set(Settings.model_fields)
    if unknown:
        raise TypeError(f"未知配置项：{sorted(unknown)}")
    injected = {"DATABASE_URL": TEST_DSN, "REDIS_URL": TEST_REDIS_URL}
    previous = {key: os.environ.get(key) for key in injected}
    os.environ.update(injected)
    try:
        return Settings(_env_file=None, **{**TEST_OVERRIDES, **overrides})
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def unique(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


async def search(
    store: Any,
    tenant: TenantContext,
    kb_id: str,
    text: str = "营业收入",
    *,
    top_k: int = 8,
    dimensions: int = 16,
    vector_text: str | None = None,
    **overrides: Any,
) -> list[Any]:
    """按端口签名调用混合检索；测试不必重复拼 QuerySpec/Options。

    ``vector_text`` 用于「问题措辞」与「向量检索词」不同的场景（验证 BM25 独立贡献）。
    """
    options = SearchOptions(top_k=top_k, candidates_per_channel=max(top_k * 4, 20), **overrides)
    return await store.hybrid_search(
        tenant,
        kb_id,
        [QuerySpec(text=text, vector=text_vector(vector_text or text, dimensions))],
        options,
    )


async def parse_drafts(
    content: bytes,
    filename: str,
    document_id: str,
    *,
    target_chars: int = 64,
) -> list[ChunkDraft]:
    """把原始字节解析并切成单级块（无重叠），供索引契约用例复用。"""
    blocks = await BuiltinParser().parse(content, filename)
    return chunk_blocks(
        blocks,
        document_id=document_id,
        filename=filename,
        target_chars=target_chars,
        overlap_chars=0,
    )


async def seed_active_index(
    store: PostgresStore,
    tenant: Any,
    kb_id: str,
    drafts: Sequence[ChunkDraft],
) -> tuple[str, int]:
    """写入确定性 16 维向量并激活索引；返回 (index_version_id, 写入块数)。"""
    index_id = await store.create_index_version(tenant.context, kb_id, "test:16dim", 16)
    count = await store.replace_chunks(
        tenant.context,
        index_id,
        list(zip(drafts, [text_vector(draft.text, 16) for draft in drafts], strict=True)),
    )
    await store.activate_index(tenant.context, index_id, kb_id)
    return index_id, count


class TenantCredentials(NamedTuple):
    context: TenantContext
    api_key: str


# ---------------------------------------------------------------- fake 模型


def text_vector(text: str, dimensions: int = 16) -> list[float]:
    """字符 bigram 哈希 → 归一化向量；相同措辞的问题与证据必有较高余弦相似度。"""
    compact = re.sub(r"\s+", "", text.lower())
    grams = [compact[i : i + 2] for i in range(len(compact) - 1)]
    grams.extend(re.findall(r"[a-z0-9]+", compact))
    vector = [0.0] * dimensions
    for gram in grams:
        digest = hashlib.sha1(gram.encode("utf-8")).digest()
        vector[digest[0] % dimensions] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class FakeEmbedding:
    """确定性嵌入；``fail=True`` 用于模拟模型服务停机。"""

    def __init__(self, dimensions: int = 16, *, fail: bool = False) -> None:
        self._dimensions = dimensions
        self._fail = fail
        self.calls: list[list[str]] = []

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self._fail:
            raise ModelError("fake embedding service down")
        return [text_vector(text, self._dimensions) for text in texts]


def _bigram_overlap(left: str, right: str) -> float:
    left_grams = {left[i : i + 2] for i in range(len(left) - 1)}
    right_grams = {right[i : i + 2] for i in range(len(right) - 1)}
    if not left_grams:
        return 0.0
    return len(left_grams & right_grams) / len(left_grams)


# 期间、疑问尾巴这类脚手架各句都有，拿它算重合会把「问的是什么」淹掉：
# 「2025 年第三季度」一重合，句子换成毛利率也照样过线。
_QUESTION_SCAFFOLD = (
    "第一季度",
    "第二季度",
    "第三季度",
    "第四季度",
    "年度",
    "季度",
    "是多少",
    "多少",
    "是什么",
    "怎么样",
    "如何",
    "请问",
)


def _asked_terms(question: str) -> set[str]:
    """问题里真正在问的内容词二元组：去掉年份数字、期次与疑问尾巴。"""
    stripped = re.sub(r"[0-9]+", "", question)
    for token in _QUESTION_SCAFFOLD:
        stripped = stripped.replace(token, "")
    chars = re.sub(r"[^\u4e00-\u9fff]", "", stripped).replace("年", "")
    return {chars[i : i + 2] for i in range(len(chars) - 1)}


_EVIDENCE_BLOCK = re.compile(r"\[S(\d+)\][^\n]*\n(.*?)(?=\n\[S\d+\]|\Z)", re.DOTALL)


def default_chat_handler(question: str, evidence_text: str) -> dict[str, Any]:
    """模拟「模型依据证据作答、证据不足返回空 claims」的契约行为。

    在所有证据块里挑既回答了问题、又与问题字面重合最高的整句作为断言：天然带引用、
    数字可回查。只选命中问题内容词的句子——期间、疑问词不算内容词，否则「问毛利率
    答净利润」这种错位会因为「2025 年第三季度」重合而过线。没有句子命中内容词时
    返回空 claims，触发 ``ModelAbstained`` 拒答。
    """
    asked = _asked_terms(question)
    candidates: list[tuple[str, str]] = []
    for block in _EVIDENCE_BLOCK.finditer(evidence_text):
        citation = f"S{block.group(1)}"
        for line in re.split(r"(?<=[。！？；.!?])\s*|\n", block.group(2)):
            sentence = line.strip()
            if len(sentence) >= 8 and (not asked or asked & _asked_terms(sentence)):
                candidates.append((citation, sentence))
    if not candidates:
        return {"claims": []}
    citation, best = max(candidates, key=lambda item: _bigram_overlap(question, item[1]))
    if _bigram_overlap(question, best) < 0.20:
        return {"claims": []}
    return {"claims": [{"text": best, "citations": [citation], "derived": False}]}


ChatHandler = Callable[[str, str], dict[str, Any] | Exception]
REWRITE_HINT = "查询改写器"
_QUESTION_NOISE = ("是多少", "多少", "是什么", "怎么样", "如何", "请问", "？", "?")


def fake_rewrites(question: str) -> list[str]:
    """确定性的「伪改写」：去掉疑问尾巴，只留实体 + 指标，用来验证改写链路接通。"""
    stripped = question.strip()
    for token in _QUESTION_NOISE:
        stripped = stripped.replace(token, "")
    stripped = stripped.strip(" ，,。")
    variants = [stripped] if stripped and stripped != question.strip() else []
    return variants[:2]


class ScriptedChat:
    """可脚本化生成：返回 dict、抛异常、或按 (question, 渲染证据) 动态决定。

    改写请求走单独分支：``domain/retrieval`` 的 system prompt 与生成完全不同，
    这里据提示词分流，避免把「改写」当成「作答」返回 claims。
    """

    def __init__(self, handler: ChatHandler | None = None) -> None:
        self.handler: ChatHandler = handler or default_chat_handler
        self.prompts: list[str] = []
        self.rewrite_prompts: list[str] = []

    async def complete_json(self, *, system: str, user: str) -> dict[str, Any]:
        if REWRITE_HINT in system:
            self.rewrite_prompts.append(user)
            question = user.split("\n", 1)[0].removeprefix("问题：")
            return {"queries": fake_rewrites(question)}
        self.prompts.append(user)
        question = user.split("\n", 1)[0].removeprefix("问题：")
        result = self.handler(question, user)
        if isinstance(result, Exception):
            raise result
        return result


def make_models(
    embedding: FakeEmbedding | None = None,
    chat: ScriptedChat | None = None,
    rerank: Any = None,
) -> ModelBundle:
    return ModelBundle(
        embedding=embedding or FakeEmbedding(),
        chat=chat or ScriptedChat(),
        rerank=rerank,
        client=httpx.AsyncClient(),
    )


# ---------------------------------------------------------------- 依赖与客户端


def make_dependencies(
    settings: Settings,
    *,
    store: PostgresStore | None = None,
    cache: RedisCache | None = None,
    embedding: FakeEmbedding | None = None,
    chat: ScriptedChat | None = None,
) -> Dependencies:
    return Dependencies(
        settings=settings,
        store=store or PostgresStore(settings),
        models=make_models(embedding, chat),
        cache=cache or RedisCache(settings),
        parser=BuiltinParser(),
    )


def make_client(
    settings: Settings,
    *,
    embedding: FakeEmbedding | None = None,
    chat: ScriptedChat | None = None,
) -> TestClient:
    """注入独立 lifespan 的 TestClient；用 ``with make_client(...) as client``。"""

    @contextlib.asynccontextmanager
    async def injected_lifespan(application: Any) -> Iterator[None]:
        injected_store = PostgresStore(settings)
        injected_cache = RedisCache(settings)
        injected_models = make_models(embedding, chat)
        application.state.dependencies = Dependencies(
            settings=settings,
            store=injected_store,
            models=injected_models,
            cache=injected_cache,
            parser=BuiltinParser(),
        )
        try:
            yield
        finally:
            await injected_models.aclose()
            await injected_cache.aclose()
            await injected_store.aclose()

    app.router.lifespan_context = injected_lifespan
    return TestClient(app)
