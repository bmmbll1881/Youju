"""进程内运行指标：让「服务现在怎么样」不再只能靠翻日志。

设计取舍：

* **进程内、无依赖**：不引入 Prometheus 客户端或时序库。个人自部署场景下，
  起一个额外的 exporter 比指标本身更麻烦；需要接监控时把这个快照丢给 exporter 即可。
* **有界内存**：延迟样本只保留最近 ``_MAX_SAMPLES`` 次，避免长跑进程内存缓慢增长。
* **按路由归一**：``/v1/chat/completions`` 等固定路径直接统计；带参数的路径归到父路径，
  防止指标基数随用户输入膨胀。

注意：多 worker 部署时指标是**各自进程独立**的（与 sqlite 会话锁同理）。
要汇总就看每个 worker 的 ``/metrics``，或改用 Redis 方案。
"""

from __future__ import annotations

import re
import threading
import time
from collections import Counter, deque
from typing import Any

#: 每个路由保留的延迟样本数
_MAX_SAMPLES = 500
#: 延迟分位计算用到的分位点
_PERCENTILES = (50, 95, 99)


class Metrics:
    """线程安全的最小指标集合：请求计数、状态码分布、延迟分位、错误分类。"""

    def __init__(self, max_samples: int = _MAX_SAMPLES) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._requests: Counter[tuple[str, str, int]] = Counter()
        self._errors: Counter[str] = Counter()
        self._latencies: dict[str, deque[float]] = {}
        self._max_samples = max_samples
        self._in_flight = 0
        # 进程级 token 与成本累计（每次 run 结束时由 API 层记账，含失败请求）
        self._usage_runs = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._cost_cny = 0.0
        # 知识库侧结果：路由分布、失败类型、拒答原因。
        # RAG 服务在另一个进程里，它的 trace 这里看不到；Agent 拿到的
        # status / failure_type / reason 就是最省事的观测口径。
        self._knowledge_queries = 0
        self._knowledge_status: Counter[str] = Counter()
        self._knowledge_failure: Counter[str] = Counter()
        self._knowledge_reasons: Counter[str] = Counter()

    def begin(self) -> None:
        with self._lock:
            self._in_flight += 1

    def finish(
        self, route: str, status_code: int, duration_ms: float, error_kind: str = ""
    ) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            self._requests[(route, _method_bucket(status_code), status_code)] += 1
            if error_kind:
                self._errors[error_kind] += 1
            samples = self._latencies.setdefault(route, deque(maxlen=self._max_samples))
            samples.append(duration_ms)

    def note_usage(self, prompt_tokens: int, completion_tokens: int, cost_cny: float) -> None:
        """累计一次 run 的 token 与成本。

        故意**不**按请求成败区分：失败请求同样消耗了 token，排查成本异常时这部分最容易被忽略。
        """
        with self._lock:
            self._usage_runs += 1
            self._prompt_tokens += int(prompt_tokens or 0)
            self._completion_tokens += int(completion_tokens or 0)
            self._cost_cny = round(self._cost_cny + float(cost_cny or 0.0), 6)

    def note_error(self, kind: str) -> None:
        """记录一次错误分类结果（缺 Key / 鉴权失败 / 限流 / 网络……）。"""
        with self._lock:
            self._errors[kind] += 1

    def note_knowledge(
        self,
        status: str,
        failure_type: str | None = None,
        reason: str | None = None,
    ) -> None:
        """记录一次知识库查询的结果。

        关注点是**拒答**：只看 HTTP 200 看不出「答了还是拒了」，
        而拒答原因正是回答质量问题的那一半（缺哪条证据、哪个时间对不上）。
        """
        with self._lock:
            self._knowledge_queries += 1
            self._knowledge_status[status or "unknown"] += 1
            if failure_type:
                self._knowledge_failure[failure_type] += 1
            if reason:
                # 原因里带具体数字（「缺 2024年第一季度的证据」），按结构归一，
                # 免得基数随语料无限增长
                self._knowledge_reasons[_reason_bucket(reason)] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            requests = [
                {"route": route, "class": klass, "status": status, "count": count}
                for (route, klass, status), count in sorted(self._requests.items())
            ]
            latencies = {
                route: percentiles(list(samples))
                for route, samples in sorted(self._latencies.items())
            }
            total = sum(self._requests.values())
            errors = dict(self._errors)
            in_flight = self._in_flight
            usage = {
                "runs": self._usage_runs,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "total_tokens": self._prompt_tokens + self._completion_tokens,
                "cost_cny": self._cost_cny,
            }
            knowledge = {
                "queries": self._knowledge_queries,
                "by_status": dict(sorted(self._knowledge_status.items())),
                "by_failure_type": dict(sorted(self._knowledge_failure.items())),
                "by_reason": dict(
                    sorted(self._knowledge_reasons.items(), key=lambda item: -item[1])[
                        :_REASON_KEEP
                    ]
                ),
            }
        return {
            "uptime_seconds": round(time.time() - self._started_at, 1),
            "requests_total": total,
            "in_flight": in_flight,
            "requests": requests,
            "latency_ms": latencies,
            "error_kinds": errors,
            "knowledge": knowledge,
            "usage": usage,
        }


#: 拒答原因保留前 N 条
_REASON_KEEP = 15


def _reason_bucket(reason: str) -> str:
    """把具体原因归一成稳定的键：数字换成 #，保留判断结构。"""
    text = re.sub(r"[0-9]+(?:\.[0-9]+)?", "#", reason or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:120] or "unknown"


def _method_bucket(status_code: int) -> str:
    """把状态码归到 2xx/4xx/5xx，便于快速看健康度。"""
    return f"{status_code // 100}xx"


def percentiles(samples: list[float], points: tuple[int, ...] = _PERCENTILES) -> dict[str, float]:
    """计算分位数摘要（p50/p95/p99 + max + samples）。

    公开而非下划线私有：评测模块（``text_react_agent.evaluation``）的耗时汇总需要
    完全相同的口径，复用同一份实现，避免两处各写一套分位算法后对比数据不可比。

    知识点：分位用「最近秩」近似（``round(p/100 * (n-1))`` 取有序数组下标），
    实现 O(n log n) 排序、O(1) 查询，样本量小（进程内 ≤ 500）时足够且无依赖。
    """
    if not samples:
        return {}
    ordered = sorted(samples)
    result: dict[str, float] = {}
    for point in points:
        index = min(len(ordered) - 1, max(0, round((point / 100) * (len(ordered) - 1))))
        result[f"p{point}"] = round(ordered[index], 1)
    result["max"] = round(ordered[-1], 1)
    result["samples"] = len(ordered)
    return result


#: 向后兼容别名：既有内部调用点/测试仍可用旧名字。
_percentiles = percentiles


#: 进程级单例，API 与测试共用
METRICS = Metrics()
