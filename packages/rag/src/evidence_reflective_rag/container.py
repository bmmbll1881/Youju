"""依赖装配容器：集中构造各组件并注入配置化的阈值/权重。

把散落在各组件里的关键阈值（门控、rerank 权重、答案选择权重、校验覆盖率）通过
``Settings`` 统一注入，默认值来自 ``thresholds.py``，行为与改造前一致但可通过
``RAG_*`` 环境变量覆盖（知识点：依赖注入 / 配置外置）。
"""

from __future__ import annotations

from .answer import AnswerSelector
from .components import RagComponents
from .config import Settings
from .db import Database
from .evidence import EvidenceGate, EvidenceSetBuilder
from .failure_attribution import FailureAttributor
from .graph import RagGraphService
from .ingestion import IngestionService, ObjectStore
from .models import ExtractiveAnswerClient
from .reflection import ReflectionExecutor, ReflectionPlanner
from .repositories import Repository
from .rerank import Reranker
from .retrieval import DenseRetriever
from .thresholds import (
    DEFAULT_MIN_MARGIN,
    DEFAULT_MIN_SCORE,
    EVIDENCE_MIN_MARGIN_BY_BACKEND,
    EVIDENCE_MIN_SCORE_BY_BACKEND,
)
from .verifier import VerificationService


def _backend_table(settings, attr: str, fallback: dict[str, float]) -> dict[str, float]:
    """读取配置里的按后端阈值表；缺省时回落到 thresholds.py 常量。"""
    return getattr(settings, attr, None) or fallback


def _resolve_min_score(settings) -> float:
    """显式配置优先；未配置时按嵌入后端取默认阈值。"""
    if settings.evidence_min_score is not None:
        return settings.evidence_min_score
    table = _backend_table(settings, "evidence_min_score_by_backend", EVIDENCE_MIN_SCORE_BY_BACKEND)
    return table.get(settings.embedding_provider, DEFAULT_MIN_SCORE)


def _resolve_min_margin(settings) -> float:
    """显式配置优先；未配置时按嵌入后端取默认分差门槛。"""
    if settings.evidence_min_margin is not None:
        return settings.evidence_min_margin
    table = _backend_table(
        settings, "evidence_min_margin_by_backend", EVIDENCE_MIN_MARGIN_BY_BACKEND
    )
    return table.get(settings.embedding_provider, DEFAULT_MIN_MARGIN)


class Container:  # 方便集中导入
    def __init__(self, settings=None):
        # 1. 配置（如果没传就用默认）
        self.settings = settings or Settings()

        # 2. 数据库层
        self.db = Database(self.settings.data_dir)

        # 3. Repository 层（依赖 db）
        self.repository = Repository(self.db)

        # 4. 对象存储层（依赖 data_dir）
        self.object_store = ObjectStore(self.settings.data_dir)

        # 5. 业务服务层（依赖 object_store + repository）
        self.ingestion = IngestionService(self.object_store, self.repository, self.settings)

        # 6. 检索与问答服务层
        self.retriever = DenseRetriever(self.repository, self.settings)
        # 索引版本激活/重建后联动失效查询结果缓存（避免循环 import：以回调注入）。
        self.ingestion.register_cache_invalidator(self.retriever.invalidate_cache)
        self.reranker = Reranker(
            top_n=self.settings.rerank_top_n,
            weights=self.settings.rerank_weights,
        )
        self.evidence_builder = EvidenceSetBuilder()
        self.evidence_gate = EvidenceGate(
            min_score=_resolve_min_score(self.settings),
            min_margin=_resolve_min_margin(self.settings),
        )
        # 阈值必须跟着**实际使用的向量空间**走（索引 provenance 优先于当前配置）：
        # 配置是语义后端、索引是确定性建的情况下，沿用 0.20/0.14 会把 0.14 的正确证据
        # 判成「不足」，服务没挂但答不出来（实测 3 条成功用例被误拒答）。
        score_table = _backend_table(
            self.settings, "evidence_min_score_by_backend", EVIDENCE_MIN_SCORE_BY_BACKEND
        )
        margin_table = _backend_table(
            self.settings, "evidence_min_margin_by_backend", EVIDENCE_MIN_MARGIN_BY_BACKEND
        )
        self.deterministic_gate = EvidenceGate(
            min_score=score_table.get(
                "deterministic", EVIDENCE_MIN_SCORE_BY_BACKEND["deterministic"]
            ),
            min_margin=margin_table.get(
                "deterministic", EVIDENCE_MIN_MARGIN_BY_BACKEND["deterministic"]
            ),
        )
        self.answer_generator = ExtractiveAnswerClient(
            selector=AnswerSelector(
                max_sentences=self.settings.answer_max_sentences,
                min_score=self.settings.answer_min_score,
                score_ratio=self.settings.answer_score_ratio,
                weights=self.settings.answer_selector_weights,
            ),
            max_sentences=self.settings.answer_max_sentences,
            min_score=self.settings.answer_min_score,
            score_ratio=self.settings.answer_score_ratio,
        )
        self.verifier = VerificationService(
            coverage_threshold=self.settings.verifier_coverage_threshold
        )
        self.failure_attributor = FailureAttributor()
        self.reflection_planner = ReflectionPlanner()
        # 反思只用确定性策略（拆解缺失事实 / 时间约束 / 词面扩展）。
        # 不引入第二个 LLM 调用：重试路径必须是可复现、可离线测试的。
        self.reflection_executor = ReflectionExecutor(
            max_queries_per_reflection=self.settings.reflection_max_queries,
        )
        self.components = RagComponents(
            repository=self.repository,
            retriever=self.retriever,
            evidence_builder=self.evidence_builder,
            gate=self.evidence_gate,
            gate_resolver=self.evidence_gate_for,
            generator=self.answer_generator,
            verifier=self.verifier,
            failure_attributor=self.failure_attributor,
            reflection_planner=self.reflection_planner,
            reflection_executor=self.reflection_executor,
            settings=self.settings,
            reranker=self.reranker if self.settings.enable_rerank else None,
        )
        self.agent = RagGraphService(self.components)

    def evidence_gate_for(self, backend: str | None) -> EvidenceGate:
        """按检索**实际使用的嵌入后端**返回门控。

        优先用确定性阈值的条件：实际后端是 ``deterministic``（无论来自索引 provenance，
        还是远端不可用后的降级）。其余情况沿用主门控（语义后端或显式配置的阈值）。
        """
        if backend == "deterministic":
            return self.deterministic_gate
        return self.evidence_gate

    def initialize(self):
        """初始化所有组件（建表、创建目录等）"""
        self.db.initialize()
        self.object_store.initialize()
