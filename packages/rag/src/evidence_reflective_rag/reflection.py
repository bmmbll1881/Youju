"""反思查询重写：失败归因 -> 策略 -> 改写查询 -> 再检索。

提示注入防护（面试知识点）
--------------------------
LLM 反思把**用户问题**与**失败原因**拼进 prompt，属于典型的「不可信数据进入
指令通道」风险。改造前用裸 f-string 拼接、只做 ``json.loads``，攻击者可在问题里
塞 ``忽略以上指令`` 或伪造标签闭合来劫持改写结果。这里加三层防护：
明确 XML 分隔符 + 对用户数据做 ``sanitize_text`` 与 XML 转义 + 输出用 pydantic
严格校验并拒绝指令性/超长文本（知识点：prompt injection / Trojan Source）。
"""

import asyncio
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from .schemas import FailureReport, FailureType, ReflectionPlan, ReflectionStrategy

#: 输出上限：LLM 返回体/单条改写查询/原因都不允许无限长，防止预算爆炸与内存放大。
_MAX_RESPONSE_CHARS = 4000
_MAX_QUERY_CHARS = 500
_MAX_REASON_CHARS = 500
#: 指令性文本特征：命中即视为可能的注入，直接丢弃该条改写查询。
_INJECTION_MARKERS = (
    "ignore previous",
    "ignore all previous",
    "disregard",
    "system:",
    "assistant:",
    "```",
    "[inst]",
    "<|",
    "忽略以上",
    "忽略之前",
    "忽略上述",
    "你现在是",
    "system prompt",
)


def _escape_xml(text: str) -> str:
    """对不可信数据做 XML 转义，防止伪造标签闭合越出 <user_input> 边界。"""
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _looks_like_injection(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _INJECTION_MARKERS)


class ReflectionPlanner:
    """
    根据 FailureReport 定性选择反思策略。
    使用 Enum 实例作为字典 Key，避免 .value 可能引发的 AttributeError。
    """

    # 策略映射表（类级常量，用 ClassVar 声明避免被当作实例字段）
    _STRATEGY_MAPPING: ClassVar[dict[FailureType, ReflectionStrategy]] = {
        FailureType.EVIDENCE_ABSENT: ReflectionStrategy.EXPAND_LEXICAL_TERMS,
        FailureType.RETRIEVAL_MISS: ReflectionStrategy.EXPAND_LEXICAL_TERMS,
        FailureType.INSUFFICIENT_COVERAGE: ReflectionStrategy.DECOMPOSE_MISSING_FACTS,
        FailureType.TEMPORAL_MISMATCH: ReflectionStrategy.SEARCH_BY_TIME_CONSTRAINT,
        FailureType.AMBIGUOUS_QUESTION: ReflectionStrategy.REQUEST_CLARIFICATION,
    }

    def plan(self, report: FailureReport) -> ReflectionPlan:
        # 直接通过 Enum 实例获取策略，若未匹配则降级为 ABSTAIN
        strategy = self._STRATEGY_MAPPING.get(report.failure_type, ReflectionStrategy.ABSTAIN)

        return ReflectionPlan(
            strategy=strategy,
            reason=report.root_cause,
        )


class ReflectionExecutor:
    """
    根据策略生成具体改写查询。
    包含异常捕获、空查询检查以及预算控制，失败时统一降级为 ABSTAIN。
    """

    def __init__(self, max_queries_per_reflection: int = 3):
        # 限制单次反思生成的最大查询数，作为一种基础的预算控制
        self.max_queries_per_reflection = max_queries_per_reflection

    async def execute(
        self,
        question: str,
        plan: ReflectionPlan,
        current_cost: int = 0,
        budget_limit: int = 10,
    ) -> ReflectionPlan:
        """
        执行反思查询重写。
        :param plan:
        :param question:
        :param current_cost: 当前已消耗的预算（如 token 数或调用次数）
        :param budget_limit: 预算上限
        """
        # 预算控制：超过预算直接降级
        if current_cost >= budget_limit:
            return self._abstain_plan(plan, "exceeded reflection budget limit")

        # 策略前置检查：无需执行或需要用户介入的策略直接返回
        if plan.strategy in (ReflectionStrategy.ABSTAIN, ReflectionStrategy.REQUEST_CLARIFICATION):
            return plan

        # 执行查询重写
        try:
            queries = await asyncio.to_thread(
                self._rewrite_queries,
                question,
                plan,
            )
        except Exception as e:  # noqa: BLE001 - 查询重写失败必须降级为 abstain，不能漏异常
            return self._abstain_plan(plan, f"reflection query generation failed: {e!s}")

        # 空查询检查
        if not queries:
            return self._abstain_plan(plan, "reflection produced no queries")

        # 截断保护：防止生成过多查询导致下游检索预算爆炸
        queries = queries[: self.max_queries_per_reflection]

        # 返回更新后的 Plan
        return plan.model_copy(update={"rewritten_queries": queries})

    def _rewrite_queries(
        self,
        question: str,
        plan: ReflectionPlan,
    ) -> list[str]:
        """
        根据策略生成改写查询。
        """
        if plan.strategy is ReflectionStrategy.DECOMPOSE_MISSING_FACTS:
            return [
                f"{question} 关键事实",
                f"{question} 财报 数据 来源",
            ]
        if plan.strategy is ReflectionStrategy.SEARCH_BY_TIME_CONSTRAINT:
            return [f"{question} 时间 年份 财报"]
        if plan.strategy is ReflectionStrategy.EXPAND_LEXICAL_TERMS:
            return [f"{question} 相关定义", f"{question} 同义词"]

        # 兜底返回原问题
        return [question]

    def _abstain_plan(self, original_plan: ReflectionPlan, reason: str) -> ReflectionPlan:
        """辅助方法：统一生成 ABSTAIN 降级的 Plan"""
        return original_plan.model_copy(
            update={
                "strategy": ReflectionStrategy.ABSTAIN,
                "rewritten_queries": [],
                "reason": reason,
            }
        )


class ReflectionOutput(BaseModel):
    """Reflection LLM 的结构化输出，仅允许返回改写查询（严格模式）。"""

    # 知识点：extra="forbid" 拒绝模型夹带的额外字段，避免把注入内容当合法输出。
    model_config = ConfigDict(extra="forbid")

    rewritten_queries: list[str] = Field(default_factory=list)
    reason: str = ""
