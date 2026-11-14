"""可配置的 Agent 评测引擎：任务套件、指标记录、结果汇总与回归对比。

解决什么问题
------------
仓库里的 ``evaluation/eval_runner.py`` 是「脚本」形态：它把「跑一次 Agent、拼输出、
断言期望、算通过率、写 JSON」全揉在一个 ``evaluate()`` 里，且期望匹配逻辑只对内联的
``check_expected`` 可用。结果是：

* 想加一类新指标（token 成本、P95 时延、自定义业务分）必须改脚本；
* 想回答「这次改动比上次好还是坏」只能人工 diff 两份 report.json；
* 想在服务进程内（例如 ``/metrics`` 旁边）复用评测能力，只能 ``subprocess`` 调脚本。

本模块把评测拆成四层，每层都可单独复用与单独测试：

1. **任务层** ``EvalCase`` / ``EvalSuite``：从 JSON 加载、逐字段校验、按名称/标签筛选；
2. **执行层** ``EvalRunner``：注入任意 ``async (case) -> str | EvalOutcome``，带单例超时、
   异常兜底与 ``expected_error`` 语义，绝不因一条用例失败中断整套；
3. **指标层** ``MetricRecorder``：线程安全的观测/计数器，按名聚合（count/sum/mean/p50/p95/max）；
4. **汇总与对比层** ``EvalReport`` / ``compare_reports``：把结果与指标固化成可存档 JSON，
   并与基线逐用例比对，区分 ``regressed`` / ``fixed`` / ``added`` / ``removed``。

设计要点（面试知识点）
----------------------
* **依赖注入 + 纯函数**：``EvalRunner`` 只依赖一个可调用对象，因此离线可测、无需真实 LLM；
  ``compare_reports`` 是纯函数（输入两份报告 → 输出对比），天然可单测。
* **指标口径统一**：分位计算复用 ``metrics.percentiles``，评测与服务监控不会出现
  「两套 P95 算法算出的数字对不上」。
* **回归门禁**：对比结果带 ``gate_passed``，配合 ``fail_under`` 可直接当 CI 门槛；
  阈值下降用 ``tolerance`` 表达，避免浮点抖动把流水线搞红。
* **稳定可读的错误码**：套件非法抛 ``EvaluationError``、门禁失败抛 ``EvaluationRegression``，
  都来自 ``errors.py`` 的分层体系，对外不泄漏内部堆栈。
"""

from __future__ import annotations

import asyncio
import json
import platform
import re
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from text_react_agent import config as config_module
from text_react_agent.errors import EvaluationError, EvaluationRegression
from text_react_agent.logger import log_event
from text_react_agent.metrics import percentiles

#: 报告格式版本：字段语义变更时递增，便于旧基线文件被识别而不是静默误比。
REPORT_SCHEMA_VERSION = 1

#: 单条用例的结局（用于报告与回归比对）。
STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
STATUS_ERROR = "error"

#: 回归比对中的变更类型。
CHANGE_REGRESSED = "regressed"
CHANGE_FIXED = "fixed"
CHANGE_ADDED = "added"
CHANGE_REMOVED = "removed"
CHANGE_UNCHANGED = "unchanged"


def _utc_now_iso() -> str:
    """UTC 时间戳（秒级，带时区），报告里不出现本地时区歧义。"""
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------- 期望匹配（单一实现）


def check_expected(output: str, expected: Any) -> bool:
    """判断输出是否满足期望；**全仓唯一实现**，脚本与引擎共用。

    支持的期望形态：

    * ``list[str]``：全部子串都要出现（大小写不敏感）；
    * ``{"all": [...], "any": [...], "regex": [...]}``：分别表示「全部命中」「至少一个」
      「全部正则命中」，三者可组合；
    * ``None``：不做断言（冒烟用例，只要能跑完）；
    * 其它类型：视为非法期望，直接失败（避免「写错了期望却一直绿」）。

    知识点：把「期望 DSL」收敛到一个纯函数，是评测可信度的前提——它一旦有第二份实现，
    两份就会在边界（大小写、空列表、正则标志位）上悄悄分叉。
    """
    if expected is None:
        return True
    if isinstance(expected, str):
        return expected.lower() in (output or "").lower()
    if isinstance(expected, (list, tuple)):
        return all(str(item).lower() in (output or "").lower() for item in expected)
    if isinstance(expected, Mapping):
        unknown = set(expected) - {"all", "any", "regex"}
        if unknown:
            raise EvaluationError(f"expected 含未知键：{sorted(unknown)}")
        lowered = (output or "").lower()
        if not all(str(item).lower() in lowered for item in expected.get("all", ())):
            return False
        any_items = expected.get("any", ())
        if any_items and not any(str(item).lower() in lowered for item in any_items):
            return False
        return all(
            re.search(pattern, output or "", re.IGNORECASE) for pattern in expected.get("regex", ())
        )
    raise EvaluationError(f"expected 类型不受支持：{type(expected).__name__}")


# ---------------------------------------------------------------- 任务层


@dataclass(frozen=True, slots=True)
class EvalCase:
    """一条评测用例。

    Attributes:
        name: 用例唯一名（回归对比的主键，重名直接判配置非法）
        prompt: 交给 Agent 的任务文本
        expected: 期望（见 :func:`check_expected`）；``None`` 表示只做冒烟
        category: 分组名，用于分类通过率
        tags: 标签，便于按 ``--tags`` 筛选
        max_steps: 覆盖单例最大步数
        expected_error: 期望抛错的关键字（子串匹配），用于测错误路径
        metadata: 透传给执行器的附加参数（例如知识库名、固定种子）
    """

    name: str
    prompt: str
    expected: Any = None
    category: str = "uncategorized"
    tags: tuple[str, ...] = ()
    max_steps: int | None = None
    expected_error: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EvalCase:
        """从 JSON 字典构造并校验；缺字段/类型不符抛 :class:`EvaluationError`。

        知识点：配置即校验（fail-fast）。评测套件是人工维护的，错误越早暴露越省时间；
        这里不做「猜默认值」的宽容解析，只对确实可选的字段给默认。
        """
        if not isinstance(raw, Mapping):
            raise EvaluationError(f"用例必须是对象，收到 {type(raw).__name__}")
        name = raw.get("name")
        prompt = raw.get("prompt")
        if not isinstance(name, str) or not name.strip():
            raise EvaluationError("用例缺少非空 name")
        if not isinstance(prompt, str) or not prompt.strip():
            raise EvaluationError(f"用例 {name} 缺少非空 prompt")
        max_steps = raw.get("max_steps")
        if max_steps is not None and (not isinstance(max_steps, int) or max_steps <= 0):
            raise EvaluationError(f"用例 {name} 的 max_steps 必须是正整数")
        tags = raw.get("tags") or ()
        if not isinstance(tags, (list, tuple)) or any(not isinstance(tag, str) for tag in tags):
            raise EvaluationError(f"用例 {name} 的 tags 必须是字符串数组")
        expected_error = raw.get("expected_error")
        if expected_error is not None and not isinstance(expected_error, str):
            raise EvaluationError(f"用例 {name} 的 expected_error 必须是字符串")
        metadata = raw.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            raise EvaluationError(f"用例 {name} 的 metadata 必须是对象")
        return cls(
            name=name.strip(),
            prompt=prompt,
            expected=raw.get("expected"),
            category=str(raw.get("category") or "uncategorized"),
            tags=tuple(tags),
            max_steps=max_steps,
            expected_error=expected_error,
            metadata=dict(metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        """序列化回 JSON 兼容结构（报告里保留用例定义，便于复现）。"""
        return {
            "name": self.name,
            "prompt": self.prompt,
            "expected": self.expected,
            "category": self.category,
            "tags": list(self.tags),
            "max_steps": self.max_steps,
            "expected_error": self.expected_error,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class EvalSuite:
    """一组用例，可来自 JSON 文件、内存列表或另一次评测的快照。"""

    name: str
    cases: tuple[EvalCase, ...]

    def __post_init__(self) -> None:
        if not self.cases:
            raise EvaluationError(f"评测套件 {self.name} 为空")
        names = [case.name for case in self.cases]
        duplicated = sorted({name for name in names if names.count(name) > 1})
        if duplicated:
            raise EvaluationError(f"评测套件 {self.name} 存在重名用例：{duplicated}")

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self):
        return iter(self.cases)

    @classmethod
    def from_cases(cls, name: str, cases: Iterable[EvalCase]) -> EvalSuite:
        return cls(name=name, cases=tuple(cases))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, default_name: str = "suite") -> EvalSuite:
        """支持两种 JSON 形态：``{"name":..., "cases":[...]}`` 或裸数组。"""
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            return cls.from_cases(default_name, (EvalCase.from_dict(item) for item in raw))
        cases = raw.get("cases")
        if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)):
            raise EvaluationError("套件必须包含 cases 数组")
        return cls.from_cases(str(raw.get("name") or default_name), map(EvalCase.from_dict, cases))

    @classmethod
    def from_json(cls, path: str | Path) -> EvalSuite:
        """从磁盘加载套件；解析失败/不存在都转成带错误码的领域异常。"""
        target = Path(path)
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise EvaluationError(f"评测套件不存在：{target}") from error
        except json.JSONDecodeError as error:
            raise EvaluationError(f"评测套件不是合法 JSON：{target}") from error
        return cls.from_dict(raw, default_name=target.stem)

    def select(self, names: Iterable[str] | None = None) -> EvalSuite:
        """按名称筛选；指定了不存在的名字时报错而不是静默返回空套件。"""
        wanted = [name for name in (names or []) if name]
        if not wanted:
            return self
        missing = sorted(set(wanted) - {case.name for case in self.cases})
        if missing:
            raise EvaluationError(f"套件 {self.name} 中不存在这些用例：{missing}")
        return EvalSuite.from_cases(self.name, (c for c in self.cases if c.name in set(wanted)))

    def filter_tags(self, tags: Iterable[str] | None = None) -> EvalSuite:
        """按标签筛选（命中任意一个即保留）；结果为空时报错。"""
        wanted = {tag for tag in (tags or []) if tag}
        if not wanted:
            return self
        selected = tuple(case for case in self.cases if wanted & set(case.tags))
        if not selected:
            raise EvaluationError(f"套件 {self.name} 没有标签命中 {sorted(wanted)} 的用例")
        return EvalSuite.from_cases(self.name, selected)


# ---------------------------------------------------------------- 指标层


class MetricRecorder:
    """线程安全的指标记录器：按名字累积样本与计数，查询时聚合。

    知识点：**直方图存原始样本、分位在读取时算**。写入路径只做 append（O(1)），
    避免每次观测都维护桶结构；样本量受评测用例数限制，内存可控。
    一把 ``RLock`` 覆盖读改写，``snapshot()`` 返回副本，调用方遍历时不会被并发写入打断。
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._samples: dict[str, list[float]] = {}
        self._counters: dict[str, int] = {}

    def observe(self, name: str, value: float) -> None:
        """记录一个数值样本（时延、token、成本、自定义业务分等）。"""
        with self._lock:
            self._samples.setdefault(name, []).append(float(value))

    def increment(self, name: str, delta: int = 1) -> None:
        """计数型指标（重试次数、拒答次数、工具调用次数）。"""
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + int(delta)

    def merge(self, values: Mapping[str, float]) -> None:
        """把一次执行返回的自定义指标批量并入。"""
        for name, value in values.items():
            self.observe(name, value)

    def snapshot(self) -> dict[str, dict[str, float]]:
        """返回 ``{指标名: {count,sum,mean,p50,p95,max}}`` 的纯数据快照。"""
        with self._lock:
            samples = {name: list(values) for name, values in self._samples.items()}
            counters = dict(self._counters)
        snapshot: dict[str, dict[str, float]] = {}
        for name, values in sorted(samples.items()):
            if not values:
                continue
            ordered = sorted(values)
            summary = percentiles(ordered)
            snapshot[name] = {
                "count": len(values),
                "sum": round(sum(values), 6),
                "mean": round(sum(values) / len(values), 6),
                "p50": summary.get("p50", 0.0),
                "p95": summary.get("p95", 0.0),
                "max": summary.get("max", 0.0),
            }
        for name, count in sorted(counters.items()):
            snapshot.setdefault(
                name, {"count": 0, "sum": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
            )
            snapshot[name]["count"] = float(count)
            snapshot[name]["sum"] = float(count)
        return snapshot


# ---------------------------------------------------------------- 执行层


@dataclass(slots=True)
class EvalOutcome:
    """一次用例执行的归一化结果。

    执行器可以只返回 ``str``（最常见），也可以返回本对象以附带步数、token、成本与
    自定义指标——引擎不需要知道 Agent 内部怎么跑。
    """

    output: str = ""
    steps: int = 0
    tokens: int = 0
    cost_cny: float = 0.0
    metrics: Mapping[str, float] = field(default_factory=dict)


#: 评测执行器：给一条用例，返回输出或归一化结果。异步是为了不阻塞事件循环。
EvalCallable = Callable[[EvalCase], Awaitable[str | EvalOutcome]]


@dataclass(slots=True)
class EvalSample:
    """单条用例的评测结果（报告的最小单元）。"""

    name: str
    category: str
    status: str
    passed: bool
    duration_ms: float
    steps: int = 0
    tokens: int = 0
    cost_cny: float = 0.0
    error: str | None = None
    output: str = ""
    metrics: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "status": self.status,
            "passed": self.passed,
            "duration_ms": self.duration_ms,
            "steps": self.steps,
            "tokens": self.tokens,
            "cost_cny": self.cost_cny,
            "error": self.error,
            "output": self.output,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EvalSample:
        return cls(
            name=str(raw["name"]),
            category=str(raw.get("category", "uncategorized")),
            status=str(raw.get("status", STATUS_FAILED)),
            passed=bool(raw.get("passed")),
            duration_ms=float(raw.get("duration_ms", 0.0)),
            steps=int(raw.get("steps", 0)),
            tokens=int(raw.get("tokens", 0)),
            cost_cny=float(raw.get("cost_cny", 0.0)),
            error=raw.get("error"),
            output=str(raw.get("output", "")),
            metrics=dict(raw.get("metrics") or {}),
        )


class EvalRunner:
    """按套件逐条执行评测，产出 :class:`EvalReport`。

    Args:
        agent: 执行器，``async (case) -> str | EvalOutcome``
        fail_under: 通过率门槛（仅写入报告，判定交给 ``report.passed``）
        max_cases: 单次最多执行多少条（防止误把大目录当套件）
        sample_timeout_seconds: 单条用例超时；超时记为 error 并继续下一条
        clock: 单调时钟注入点（测试里可替换成计数器，避免真实等待）

    设计要点：**一条用例失败不影响整批**。评测的价值在于「跑完并给出全貌」，
    异常只记进该条 ``status='error'``；只有套件本身非法才抛 ``EvaluationError``。
    """

    def __init__(
        self,
        agent: EvalCallable,
        *,
        fail_under: float | None = None,
        max_cases: int | None = None,
        sample_timeout_seconds: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
        metrics: MetricRecorder | None = None,
        on_sample: Callable[[EvalSample], None] | None = None,
    ) -> None:
        self._agent = agent
        self.fail_under = (
            config_module.config.eval_fail_under if fail_under is None else float(fail_under)
        )
        self.max_cases = (
            config_module.config.eval_max_cases if max_cases is None else int(max_cases)
        )
        self.sample_timeout_seconds = (
            config_module.config.eval_sample_timeout_seconds
            if sample_timeout_seconds is None
            else float(sample_timeout_seconds)
        )
        self._clock = clock
        self._metrics = metrics or MetricRecorder()
        self._on_sample = on_sample

    async def run(self, suite: EvalSuite) -> EvalReport:
        """执行整套评测并返回汇总报告。"""
        if len(suite) > self.max_cases:
            raise EvaluationError(
                f"套件 {suite.name} 有 {len(suite)} 条用例，超过上限 {self.max_cases}"
            )
        started_at = _utc_now_iso()
        samples: list[EvalSample] = []
        for case in suite.cases:
            sample = await self._run_case(case)
            samples.append(sample)
            if self._on_sample is not None:
                self._on_sample(sample)
        report = EvalReport(
            suite=suite.name,
            started_at=started_at,
            finished_at=_utc_now_iso(),
            samples=samples,
            metrics=self._metrics.snapshot(),
            fail_under=self.fail_under,
            environment=_environment(),
        )
        log_event(
            "eval_finished",
            "eval",
            suite=suite.name,
            total=len(samples),
            passed=sum(1 for sample in samples if sample.passed),
            pass_rate=report.summary["pass_rate"],
        )
        return report

    async def _run_case(self, case: EvalCase) -> EvalSample:
        """执行单条用例：超时/异常都收敛成样本，不向上抛。"""
        started = self._clock()
        output = ""
        steps = tokens = 0
        cost = 0.0
        custom: dict[str, float] = {}
        error: str | None = None
        status = STATUS_FAILED
        passed = False
        try:
            raw = await asyncio.wait_for(self._agent(case), timeout=self.sample_timeout_seconds)
            outcome = raw if isinstance(raw, EvalOutcome) else EvalOutcome(output=str(raw))
            output, steps, tokens, cost = (
                outcome.output,
                outcome.steps,
                outcome.tokens,
                outcome.cost_cny,
            )
            custom = dict(outcome.metrics)
            passed = check_expected(output, case.expected)
            status = STATUS_PASSED if passed else STATUS_FAILED
        except TimeoutError:
            error = f"timeout after {self.sample_timeout_seconds}s"
            status = STATUS_ERROR
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if case.expected_error and case.expected_error.lower() in str(exc).lower():
                # 预期内的错误路径：把错误文本当作「输出」参与期望匹配。
                output = str(exc)
                passed = check_expected(output, case.expected)
                status = STATUS_PASSED if passed else STATUS_FAILED
                error = None if passed else error
            else:
                status = STATUS_ERROR

        duration_ms = round((self._clock() - started) * 1000, 3)
        # 指标统一在这里落记录，保证每个样本都进同一口径的汇总。
        self._metrics.observe("duration_ms", duration_ms)
        self._metrics.observe("steps", steps)
        self._metrics.observe("tokens", tokens)
        self._metrics.observe("cost_cny", cost)
        if custom:
            self._metrics.merge(custom)
        self._metrics.increment("cases")
        if passed:
            self._metrics.increment("passed")
        log_event(
            "eval_sample",
            "eval",
            case=case.name,
            status=status,
            duration_ms=duration_ms,
            steps=steps,
        )
        return EvalSample(
            name=case.name,
            category=case.category,
            status=status,
            passed=passed,
            duration_ms=duration_ms,
            steps=steps,
            tokens=tokens,
            cost_cny=cost,
            error=error,
            output=output[:2000],
            metrics=custom,
        )


def _environment() -> dict[str, Any]:
    """记录评测环境：不同 Python/模型下比数字才有意义。"""
    return {
        "python": platform.python_version(),
        "platform": sys.platform,
        "llm_model": config_module.config.llm_model,
    }


# ---------------------------------------------------------------- 汇总层


@dataclass(slots=True)
class EvalReport:
    """一次评测的完整结果，可存档、可加载、可与基线对比。"""

    suite: str
    started_at: str
    finished_at: str
    samples: list[EvalSample]
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    fail_under: float = 0.0
    environment: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.samples)

    @property
    def passed_count(self) -> int:
        return sum(1 for sample in self.samples if sample.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed_count / self.total if self.total else 0.0

    @property
    def summary(self) -> dict[str, Any]:
        """按套件/分组汇总：总数、通过数、通过率、均步数、时延分位。"""
        durations = [sample.duration_ms for sample in self.samples]
        categories: dict[str, dict[str, Any]] = {}
        for sample in self.samples:
            group = categories.setdefault(
                sample.category, {"total": 0, "passed": 0, "pass_rate": 0.0}
            )
            group["total"] += 1
            group["passed"] += int(sample.passed)
        for group in categories.values():
            group["pass_rate"] = group["passed"] / group["total"] if group["total"] else 0.0
        return {
            "suite": self.suite,
            "total": self.total,
            "passed": self.passed_count,
            "failed": self.total - self.passed_count,
            "pass_rate": round(self.pass_rate, 6),
            "fail_under": self.fail_under,
            "average_steps": round(sum(sample.steps for sample in self.samples) / self.total, 3)
            if self.total
            else 0.0,
            "total_tokens": sum(sample.tokens for sample in self.samples),
            "total_cost_cny": round(sum(sample.cost_cny for sample in self.samples), 6),
            "duration_ms": percentiles(durations),
            "categories": categories,
        }

    def passed(self) -> bool:
        """是否达到 ``fail_under`` 门槛。"""
        return self.pass_rate >= self.fail_under

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "suite": self.suite,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "fail_under": self.fail_under,
            "environment": self.environment,
            "summary": self.summary,
            "metrics": self.metrics,
            "results": [sample.to_dict() for sample in self.samples],
        }

    def save(self, path: str | Path) -> Path:
        """写入 JSON（自动建父目录）；返回实际路径便于日志与 CI 回显。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return target

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EvalReport:
        """从报告 JSON 还原；版本不匹配时明确报错，避免与旧格式静默互比。"""
        version = raw.get("schema_version", REPORT_SCHEMA_VERSION)
        if version != REPORT_SCHEMA_VERSION:
            raise EvaluationError(f"报告格式版本不支持：{version}")
        results = raw.get("results") or []
        if not isinstance(results, Sequence):
            raise EvaluationError("报告的 results 必须是数组")
        return cls(
            suite=str(raw.get("suite", "suite")),
            started_at=str(raw.get("started_at", "")),
            finished_at=str(raw.get("finished_at", "")),
            samples=[EvalSample.from_dict(item) for item in results],
            metrics=dict(raw.get("metrics") or {}),
            fail_under=float(raw.get("fail_under", 0.0)),
            environment=dict(raw.get("environment") or {}),
        )

    @classmethod
    def load(cls, path: str | Path) -> EvalReport:
        target = Path(path)
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise EvaluationError(f"基线报告不存在：{target}") from error
        except json.JSONDecodeError as error:
            raise EvaluationError(f"基线报告不是合法 JSON：{target}") from error
        if not isinstance(raw, Mapping):
            raise EvaluationError("基线报告顶层必须是对象")
        return cls.from_dict(raw)


# ---------------------------------------------------------------- 回归对比层


@dataclass(slots=True)
class RegressionItem:
    """一条用例在两次评测之间的变化。"""

    name: str
    change: str
    baseline_passed: bool | None
    current_passed: bool | None
    duration_delta_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "change": self.change,
            "baseline_passed": self.baseline_passed,
            "current_passed": self.current_passed,
            "duration_delta_ms": self.duration_delta_ms,
        }


@dataclass(slots=True)
class ComparisonReport:
    """两次评测的对比结果与门禁结论。"""

    baseline_suite: str
    current_suite: str
    baseline_pass_rate: float
    current_pass_rate: float
    items: list[RegressionItem]
    metric_deltas: dict[str, float] = field(default_factory=dict)
    tolerance: float = 0.0
    duration_delta_pct: float = 0.0

    @property
    def pass_rate_delta(self) -> float:
        return round(self.current_pass_rate - self.baseline_pass_rate, 6)

    def by_change(self, change: str) -> list[RegressionItem]:
        return [item for item in self.items if item.change == change]

    @property
    def regression_count(self) -> int:
        return len(self.by_change(CHANGE_REGRESSED))

    def gate_passed(self) -> bool:
        """门禁判定：无回归且通过率跌幅不超过 ``tolerance``。

        知识点：同时看「逐用例回归」和「整体通过率」。只看整体会漏掉
        「修好一条、坏了另一条」的等量替换；只看逐用例则会因为用例增删导致口径漂移。
        """
        return self.regression_count == 0 and self.pass_rate_delta >= -abs(self.tolerance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_suite": self.baseline_suite,
            "current_suite": self.current_suite,
            "baseline_pass_rate": self.baseline_pass_rate,
            "current_pass_rate": self.current_pass_rate,
            "pass_rate_delta": self.pass_rate_delta,
            "regressions": self.regression_count,
            "fixed": len(self.by_change(CHANGE_FIXED)),
            "added": len(self.by_change(CHANGE_ADDED)),
            "removed": len(self.by_change(CHANGE_REMOVED)),
            "duration_delta_pct": self.duration_delta_pct,
            "metric_deltas": dict(self.metric_deltas),
            "tolerance": self.tolerance,
            "gate_passed": self.gate_passed(),
            "items": [item.to_dict() for item in self.items],
        }


def _metric_mean(report: EvalReport, name: str) -> float | None:
    entry = report.metrics.get(name)
    if not entry:
        return None
    return entry.get("mean")


def compare_reports(
    baseline: EvalReport, current: EvalReport, *, tolerance: float | None = None
) -> ComparisonReport:
    """逐用例 + 整体指标对比两次评测。

    Args:
        baseline: 基线报告（通常是主干或上一个 tag 的结果）
        current: 本次报告
        tolerance: 允许的通过率跌幅（默认取配置），用于吸收非确定性抖动

    纯函数：不读盘、不写盘、无副作用，因此可以被属性测试与快照测试直接覆盖。
    """
    limit = config_module.config.eval_regression_tolerance if tolerance is None else tolerance
    base_by_name = {sample.name: sample for sample in baseline.samples}
    cur_by_name = {sample.name: sample for sample in current.samples}

    items: list[RegressionItem] = []
    for name in sorted(set(base_by_name) | set(cur_by_name)):
        base = base_by_name.get(name)
        cur = cur_by_name.get(name)
        if base is None:
            change = CHANGE_ADDED
        elif cur is None:
            change = CHANGE_REMOVED
        elif base.passed and not cur.passed:
            change = CHANGE_REGRESSED
        elif not base.passed and cur.passed:
            change = CHANGE_FIXED
        else:
            change = CHANGE_UNCHANGED
        items.append(
            RegressionItem(
                name=name,
                change=change,
                baseline_passed=None if base is None else base.passed,
                current_passed=None if cur is None else cur.passed,
                duration_delta_ms=round(
                    (cur.duration_ms if cur else 0.0) - (base.duration_ms if base else 0.0), 3
                ),
            )
        )

    metric_deltas: dict[str, float] = {}
    for name in sorted(set(baseline.metrics) | set(current.metrics)):
        before = _metric_mean(baseline, name)
        after = _metric_mean(current, name)
        if before is None or after is None:
            continue
        metric_deltas[name] = round(after - before, 6)

    base_duration = _metric_mean(baseline, "duration_ms")
    cur_duration = _metric_mean(current, "duration_ms")
    duration_delta_pct = 0.0
    if base_duration and cur_duration is not None:
        duration_delta_pct = round((cur_duration - base_duration) / base_duration * 100, 3)
    return ComparisonReport(
        baseline_suite=baseline.suite,
        current_suite=current.suite,
        baseline_pass_rate=round(baseline.pass_rate, 6),
        current_pass_rate=round(current.pass_rate, 6),
        items=items,
        metric_deltas=metric_deltas,
        tolerance=limit,
        duration_delta_pct=duration_delta_pct,
    )


def assert_no_regression(
    baseline: EvalReport, current: EvalReport, *, tolerance: float | None = None
) -> ComparisonReport:
    """门禁版本：不通过时抛 :class:`EvaluationRegression`（带稳定错误码）。

    与 ``compare_reports`` 分开，是为了让「只想看对比」的调用方不必吞异常。
    """
    comparison = compare_reports(baseline, current, tolerance=tolerance)
    if not comparison.gate_passed():
        log_event(
            "eval_regression_gate",
            "eval",
            level="WARN",
            regressions=comparison.regression_count,
            pass_rate_delta=comparison.pass_rate_delta,
        )
        raise EvaluationRegression(
            f"评测回归：{comparison.regression_count} 条用例由通过变失败，"
            f"通过率 {comparison.baseline_pass_rate:.4f} -> {comparison.current_pass_rate:.4f}"
        )
    return comparison


__all__ = [
    "CHANGE_ADDED",
    "CHANGE_FIXED",
    "CHANGE_REGRESSED",
    "CHANGE_REMOVED",
    "CHANGE_UNCHANGED",
    "REPORT_SCHEMA_VERSION",
    "ComparisonReport",
    "EvalCallable",
    "EvalCase",
    "EvalOutcome",
    "EvalReport",
    "EvalRunner",
    "EvalSample",
    "EvalSuite",
    "MetricRecorder",
    "RegressionItem",
    "assert_no_regression",
    "check_expected",
    "compare_reports",
]
