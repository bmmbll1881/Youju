"""集中管理散落在各模块的关键阈值与权重（单一事实来源）。

解决问题
--------
门控阈值（``container.py``）、rerank 四路权重（``rerank.py``）、答案选择权重
（``answer.py``）、校验覆盖率（``verifier.py``）原先以字面量硬编码在各自文件里，
调整一个值要翻四个文件，也无法通过配置覆盖。本模块把这些常量收敛到一处，
``Settings`` 以它们为默认值，容器再把配置注入各组件——既保留原默认值（行为不变），
又允许 ``RAG_*`` 环境变量覆盖（知识点：配置外置 / 12-factor）。

为什么用「常量模块 + Settings 默认值」而不是直接引用 Settings：组件（Reranker /
AnswerSelector / Verifier）在测试里会被直接以无参构造，必须保证默认参数仍可用，
因此模块级常量是唯一不依赖容器的默认值来源。
"""

from __future__ import annotations

#: 不同嵌入空间的余弦分布差异很大，门控阈值必须各自标定（见 container._resolve_min_score）。
EVIDENCE_MIN_SCORE_BY_BACKEND: dict[str, float] = {
    "deterministic": 0.12,
    "ollama": 0.20,
    "openai-compatible": 0.20,
}
EVIDENCE_MIN_MARGIN_BY_BACKEND: dict[str, float] = {
    "deterministic": 0.06,
    "ollama": 0.14,
    "openai-compatible": 0.14,
}
#: 未知后端时的兜底阈值（与历史默认值一致）。
DEFAULT_MIN_SCORE = 0.20
DEFAULT_MIN_MARGIN = 0.14

#: rerank 四路信号权重：dense / keyword / coverage / temporal。
RERANK_WEIGHTS: tuple[float, float, float, float] = (0.40, 0.25, 0.25, 0.10)
#: 答案选择四路权重。
ANSWER_SELECTOR_WEIGHTS: tuple[float, float, float, float] = (0.35, 0.25, 0.15, 0.25)
#: 引用覆盖率阈值。
VERIFIER_COVERAGE_THRESHOLD: float = 0.5

__all__ = [
    "ANSWER_SELECTOR_WEIGHTS",
    "DEFAULT_MIN_MARGIN",
    "DEFAULT_MIN_SCORE",
    "EVIDENCE_MIN_MARGIN_BY_BACKEND",
    "EVIDENCE_MIN_SCORE_BY_BACKEND",
    "RERANK_WEIGHTS",
    "VERIFIER_COVERAGE_THRESHOLD",
]
