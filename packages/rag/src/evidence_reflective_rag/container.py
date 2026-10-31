from .components import RagComponents
from .config import Settings
from .db import Database
from .evidence import EvidenceGate, EvidenceSetBuilder
from .failure_attribution import FailureAttributor
from .graph import RagGraphService
from .ingestion import IngestionService, ObjectStore
from .models import ExtractiveAnswerClient
from .reflection import LLMReflectionExecutor, ReflectionExecutor, ReflectionPlanner
from .repositories import Repository
from .rerank import Reranker
from .retrieval import DenseRetriever
from .verifier import VerificationService

#: 不同嵌入空间的余弦分布差异很大，阈值必须各自标定：
#: 语义向量（Ollama/云端）在 0.4–0.9，字符 n-gram 只有 0.05–0.5。
_DEFAULT_MIN_SCORE = {"deterministic": 0.12, "ollama": 0.20, "openai-compatible": 0.20}
#: Top-1 与其余候选的平均分差下限。实测：库外问题 0.02–0.12，正常问题 0.08（n-gram）/0.16（语义）以上。
_DEFAULT_MIN_MARGIN = {"deterministic": 0.06, "ollama": 0.14, "openai-compatible": 0.14}


def _resolve_min_score(settings) -> float:
    """显式配置优先；未配置时按嵌入后端取默认阈值。"""
    if settings.evidence_min_score is not None:
        return settings.evidence_min_score
    return _DEFAULT_MIN_SCORE.get(settings.embedding_provider, 0.20)


def _resolve_min_margin(settings) -> float:
    """显式配置优先；未配置时按嵌入后端取默认分差门槛。"""
    if settings.evidence_min_margin is not None:
        return settings.evidence_min_margin
    return _DEFAULT_MIN_MARGIN.get(settings.embedding_provider, 0.14)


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
        self.reranker = Reranker(top_n=self.settings.rerank_top_n)
        self.evidence_builder = EvidenceSetBuilder()
        self.evidence_gate = EvidenceGate(
            min_score=_resolve_min_score(self.settings),
            min_margin=_resolve_min_margin(self.settings),
        )
        self.answer_generator = ExtractiveAnswerClient(
            max_sentences=self.settings.answer_max_sentences,
            min_score=self.settings.answer_min_score,
            score_ratio=self.settings.answer_score_ratio,
        )
        self.verifier = VerificationService()
        self.failure_attributor = FailureAttributor()
        self.reflection_planner = ReflectionPlanner()
        if self.settings.llm_api_key:
            from langchain_openai import ChatOpenAI

            reflection_model = ChatOpenAI(
                model=self.settings.llm_model,
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout_seconds,
                temperature=0,
            )
            self.reflection_executor = LLMReflectionExecutor(
                reflection_model,
                max_queries_per_reflection=self.settings.reflection_max_queries,
            )
        else:
            self.reflection_executor = ReflectionExecutor(
                max_queries_per_reflection=self.settings.reflection_max_queries,
            )
        self.components = RagComponents(
            repository=self.repository,
            retriever=self.retriever,
            evidence_builder=self.evidence_builder,
            gate=self.evidence_gate,
            generator=self.answer_generator,
            verifier=self.verifier,
            failure_attributor=self.failure_attributor,
            reflection_planner=self.reflection_planner,
            reflection_executor=self.reflection_executor,
            settings=self.settings,
            reranker=self.reranker if self.settings.enable_rerank else None,
        )
        self.agent = RagGraphService(self.components)

    def initialize(self):
        """初始化所有组件（建表、创建目录等）"""
        self.db.initialize()
        self.object_store.initialize()
