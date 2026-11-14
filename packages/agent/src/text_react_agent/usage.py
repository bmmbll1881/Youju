"""Token 用量与成本计量：把「这次问答花了多少钱」变成可观测数据。

为什么要单独一层：``call_llm`` 的返回类型是 ``str``（回答内容），大量调用方与测试依赖这个契约，
不应该为了传 usage 改成元组。这里用 **contextvars** 把「当前这次 run 的计量器」挂在协程上下文上：

* ``call_llm`` 每次拿到 ``usage`` 就 ``record_usage(...)``，不需要知道谁在跑；
* ``run_agent`` 用 ``meter_run()`` 开一个计量器，每步读增量、结束时汇总；
* 并发请求各自在独立 context 里，互不串账。

成本是**估算**：单价来自配置（``LLM_PRICE_PROMPT_PER_MTOK`` / ``LLM_PRICE_COMPLETION_PER_MTOK``），
默认取 DeepSeek 官方 deepseek-chat 标准价，**会随官方调价过时**，请按需覆盖。
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

#: 默认单价（元 / 百万 tokens）。DeepSeek deepseek-chat 标准价，以官方最新定价为准。
DEFAULT_PROMPT_PRICE_PER_MTOK = 2.0
DEFAULT_COMPLETION_PRICE_PER_MTOK = 8.0

_PRICE_ENV: dict[str, float] = {
    "LLM_PRICE_PROMPT_PER_MTOK": DEFAULT_PROMPT_PRICE_PER_MTOK,
    "LLM_PRICE_COMPLETION_PER_MTOK": DEFAULT_COMPLETION_PRICE_PER_MTOK,
}

# 知识点：模块级解析一次。改造前每次 estimate_cost() 都读两次 env 并做 float 解析；
# 单价属于启动期配置，缓存到进程生命周期结束即可。显式 reset_price_cache() 供测试
# 在 monkeypatch 环境变量后强制重读（见 tests/conftest.py 的 autouse fixture）。
_PRICE_CACHE: dict[str, float] | None = None
_PRICE_LOCK = threading.Lock()


def _parse_price(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


def reset_price_cache() -> None:
    """清空单价缓存；测试改了环境变量后调用即可让下次估算重新解析。"""
    global _PRICE_CACHE
    with _PRICE_LOCK:
        _PRICE_CACHE = None


def effective_prices() -> dict[str, float]:
    """返回当前生效的单价表（惰性解析一次，双重检查锁保护）。"""
    global _PRICE_CACHE
    if _PRICE_CACHE is None:
        with _PRICE_LOCK:
            if _PRICE_CACHE is None:
                _PRICE_CACHE = {
                    name: _parse_price(name, default) for name, default in _PRICE_ENV.items()
                }
    return _PRICE_CACHE


def _price(name: str, default: float) -> float:
    """读取单个单价（命中进程级缓存，不再每次读 env）。"""
    return effective_prices().get(name, default)


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    """按当前配置的单价估算成本（元）。"""
    prompt_price = _price("LLM_PRICE_PROMPT_PER_MTOK", DEFAULT_PROMPT_PRICE_PER_MTOK)
    completion_price = _price("LLM_PRICE_COMPLETION_PER_MTOK", DEFAULT_COMPLETION_PRICE_PER_MTOK)
    cost = (
        prompt_tokens / 1_000_000 * prompt_price + completion_tokens / 1_000_000 * completion_price
    )
    return round(cost, 6)


def format_cost(cost: float) -> str:
    """人类可读的成本展示：小于 1 分时用更多小数，避免显示成 ¥0.00。"""
    if cost <= 0:
        return "¥0"
    if cost < 0.01:
        return f"¥{cost:.6f}"
    return f"¥{cost:.4f}"


@dataclass
class UsageMeter:
    """一次 run 的用量累加器（也用于跨请求的进程级汇总）。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    cost_cny: float = 0.0
    #: 记录每次调用的增量，便于测试与排查
    per_call: list[tuple[int, int]] = field(default_factory=list)

    def add(self, prompt_tokens: int | None, completion_tokens: int | None) -> None:
        prompt = int(prompt_tokens or 0)
        completion = int(completion_tokens or 0)
        if prompt <= 0 and completion <= 0:
            return
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.calls += 1
        self.cost_cny = round(self.cost_cny + estimate_cost(prompt, completion), 6)
        self.per_call.append((prompt, completion))

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def snapshot(self) -> dict:
        """可序列化的用量快照（事件、API 响应、指标共用同一形状）。"""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
            "cost_cny": self.cost_cny,
            "cost_display": format_cost(self.cost_cny),
        }

    def delta_since(self, prompt_tokens: int, completion_tokens: int) -> tuple[int, int]:
        """返回相对某个基点的增量（用于「本步花了多少」）。"""
        return (
            self.prompt_tokens - prompt_tokens,
            self.completion_tokens - completion_tokens,
        )


#: 当前协程/任务上下文里的计量器；None 表示「没人记账」（例如单独调 call_llm 的脚本）
_CURRENT_METER: ContextVar[UsageMeter | None] = ContextVar("react_agent_usage_meter", default=None)


def current_meter() -> UsageMeter | None:
    return _CURRENT_METER.get()


def record_usage(prompt_tokens: int | None, completion_tokens: int | None) -> None:
    """记录一次 LLM 调用的用量；没有计量器时静默忽略。"""
    meter = _CURRENT_METER.get()
    if meter is not None:
        meter.add(prompt_tokens, completion_tokens)


@contextmanager
def meter_run(meter: UsageMeter | None = None):
    """在 with 块内把 ``meter`` 设为当前计量器，退出时恢复原值（支持嵌套）。"""
    active = meter if meter is not None else UsageMeter()
    token = _CURRENT_METER.set(active)
    try:
        yield active
    finally:
        _CURRENT_METER.reset(token)
