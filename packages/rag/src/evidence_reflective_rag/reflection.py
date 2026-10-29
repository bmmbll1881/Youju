import asyncio
import json
from typing import ClassVar

from pydantic import BaseModel, Field

from .schemas import FailureReport, FailureType, ReflectionPlan, ReflectionStrategy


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
    """Reflection LLM 的结构化输出，仅允许返回改写查询。"""

    rewritten_queries: list[str] = Field(default_factory=list)
    reason: str = ""


class LLMReflectionExecutor(ReflectionExecutor):
    """使用 DeepSeek LLM 生成查询，失败时降级为 ABSTAIN。"""

    def __init__(self, model, max_queries_per_reflection: int = 3):
        super().__init__(max_queries_per_reflection)
        self.model = model

    async def execute(
        self,
        question: str,
        plan: ReflectionPlan,
        current_cost: int = 0,
        budget_limit: int = 10,
    ) -> ReflectionPlan:
        if current_cost >= budget_limit:
            return self._abstain_plan(plan, "exceeded reflection budget limit")
        if plan.strategy in (
            ReflectionStrategy.ABSTAIN,
            ReflectionStrategy.REQUEST_CLARIFICATION,
        ):
            return plan

        prompt = (
            "你是 RAG 检索优化器。根据原问题和失败原因生成 1-3 个互补的检索查询。"
            '只返回 JSON，格式为 {"rewritten_queries":["..."],"reason":"..."}。\n'
            f"原问题: {question}\n"
            f"反思策略: {plan.strategy.value}\n"
            f"失败原因: {plan.reason}"
        )
        try:
            response = await self.model.ainvoke(prompt)
            content = response.content if hasattr(response, "content") else str(response)
            payload = json.loads(content)
            output = ReflectionOutput.model_validate(payload)
        except Exception as exc:  # noqa: BLE001 - LLM 客户端异常类型不可穷举，统一降级
            return self._abstain_plan(plan, f"LLM reflection failed: {exc}")

        queries = [
            query.strip()
            for query in output.rewritten_queries
            if isinstance(query, str) and query.strip()
        ][: self.max_queries_per_reflection]
        if not queries:
            return self._abstain_plan(plan, "LLM returned no valid queries")
        return plan.model_copy(
            update={
                "rewritten_queries": queries,
                "reason": output.reason or plan.reason,
            }
        )
