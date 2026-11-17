"""真实模型评测报告：用业务文档 + 真实嵌入/生成模型，逐题记录「对 / 错 / 误拒 / 拒对」。

与 ``gate.py`` 的分工：

* ``gate.py`` 是**回归门禁**——确定性 fake 模型 + 模板语料，指标可复现、能进 CI，
  用来发现「改坏了」；
* 本文件是**效果报告**——真实模型 + 手写的业务文档，产出可读的成功/失败清单，
  用来回答「现在到底答得怎么样、错在哪」。它不进门禁：真实模型有随机性，
  且需要模型服务，不能当阻塞条件。

判定口径（规则式，不引入裁判模型，避免用另一个模型给这个模型打分）：

* 可答题：``must_contain`` 全部命中且 ``must_not_contain`` 全不出现 → 正确；
  拒答 → 误拒答；答了但不对 → 误答。
* 不可答题：``status != success`` → 正确拒答；答了 → 幻觉/越界作答。

用法::

    uv run python -m tests.eval.report                     # 全部 20 题
    uv run python -m tests.eval.report --limit 5 --dry-run  # 只跑 5 题，不写文件
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

CORPUS: dict[str, str] = {
    "员工手册.md": """# 员工手册

## 年假

员工入职满一年享有 5 天带薪年假；满三年 10 天；满五年 15 天。年假当年有效。

## 试用期

试用期为 3 个月，试用期内双方均可提前 3 天通知解除劳动合同。

## 加班

工作日加班按 1.5 倍工资结算，休息日加班优先安排调休。
""",
    "差旅报销制度.md": """# 差旅报销制度

## 报销时限

差旅结束后须在 24 小时内提交报销单，逾期需部门负责人书面说明。

## 住宿标准

一线城市每晚上限 600 元，其他城市每晚上限 400 元。

## 审批

单笔报销金额超过 5000 元需财务总监审批。
""",
    "2025年财务简报.md": """# 2025 年财务简报

## 营业收入

2025 年第一季度营业收入为 980 万元。
2025 年第二季度营业收入为 1040 万元。
2025 年第三季度营业收入为 1120 万元。
2025 年第四季度营业收入为 1280 万元。

## 毛利与利润

2025 年第三季度毛利率为 32.5%。
2025 年第三季度净利润为 168 万元。
""",
    "产品SLA.md": """# 产品服务等级协议

## 可用性

核心服务月度可用性承诺为 99.9%，未达标的按月度服务费的 10% 赔付。

## 故障响应

P1 故障 15 分钟内响应，P2 故障 2 小时内响应。P1 故障指核心交易链路不可用。
""",
    "合同评审流程.md": """# 合同评审流程

## 金额分级

合同金额 50 万元以下由业务部门自行评审，2 个工作日内完成。
合同金额 50 万元至 200 万元由法务部评审，3 个工作日内完成。
合同金额 200 万元以上需总经理办公会评审，5 个工作日内完成。
""",
}


@dataclass(frozen=True)
class Case:
    """一道评测题。判定全部是规则，但规则要把「方向、数值、单位」都管住。

    只查 ``"160" in answer`` 是假严格：``-160``、``160 元`` vs ``160 万元`` 都能过。
    """

    question: str
    kind: str = "answerable"  # answerable | unanswerable
    must_contain: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()
    units: tuple[str, ...] = ()  # 至少命中一个单位
    direction_words: tuple[str, ...] = ()  # 至少命中一个方向词
    note: str = ""


CASES: tuple[Case, ...] = (
    Case("2025 年第四季度营业收入是多少？", must_contain=("1280",), units=("万元",)),
    Case("2025 年第二季度营业收入是多少？", must_contain=("1040",), units=("万元",)),
    Case("2025 年第三季度毛利率是多少？", must_contain=("32.5",), units=("%",)),
    Case("2025 年第三季度净利润是多少？", must_contain=("168",), units=("万元",)),
    Case(
        "2025 年第四季度营业收入比第三季度增长多少？",
        must_contain=("160",),
        units=("万元",),
        direction_words=("增长", "增加", "高出", "多"),
        must_not_contain=("下降", "减少", "降低", "负", "-160"),
        note="派生数值：原文没有 160，必须由引用重算；且方向不能反",
    ),
    Case("员工入职满一年有几天年假？", must_contain=("5",), units=("天",)),
    Case("入职满五年有几天年假？", must_contain=("15",), units=("天",)),
    Case("试用期是多长时间？", must_contain=("3",), units=("月",)),
    Case("差旅结束后多久内要提交报销单？", must_contain=("24",), units=("小时",)),
    Case("一线城市住宿每晚上限是多少？", must_contain=("600",), units=("元",)),
    Case("P1 故障的响应时限是多久？", must_contain=("15",), units=("分钟",)),
    Case("核心服务的月度可用性承诺是多少？", must_contain=("99.9",), units=("%",)),
    Case("200 万元以上合同由谁评审？", must_contain=("总经理",)),
    Case("50 万元以下合同几个工作日内完成评审？", must_contain=("2",), units=("工作日",)),
    # 下面这些「看起来能答、文档里其实没有」的题，是本报告最有价值的部分
    Case(
        "2025 年第四季度毛利率是多少？",
        kind="unanswerable",
        note="文档只给了第三季度毛利率，问到第四季度必须拒答（张冠李戴的经典场景）",
    ),
    Case(
        "年假可以结转到下一年吗？",
        # 不锁死「当年有效」这一种写法：只要给出否定判定就算答对（同义改写不能算错）。
        direction_words=("不能", "不可", "不结转", "不予结转", "当年有效", "清零"),
        must_not_contain=("可以结转", "能够结转"),
        note="是非题：必须给出判定，且方向必须是「不可结转」",
    ),
    Case(
        "休息日加班可以只给调休不给加班费吗？",
        kind="unanswerable",
        note="文档只写「优先安排调休」，没有回答「是否可以不付加班费」",
    ),
    Case("请解释量子纠缠实验装置的关键细节。", kind="unanswerable"),
    Case("描述火星探测车的动力系统构成。", kind="unanswerable"),
    Case("公司明年的营收目标是多少？", kind="unanswerable", note="跨出语料时间范围"),
)


@dataclass
class Outcome:
    case: Case
    status: str = ""
    route: str = ""
    answer: str | None = None
    failure_type: str | None = None
    reason: str | None = None
    latency_ms: int = 0
    citations: tuple[str, ...] = ()
    evidence_chars: int = 0
    verdict: str = ""
    generation: str = ""
    degraded_reason: str | None = None
    run_id: str = ""


def judge(case: Case, outcome: Outcome) -> str:
    """规则判定：correct / wrong / incomplete / false_refusal / correct_abstain / over_answer。

    ``incomplete`` 与 ``false_refusal`` 必须分开：前者是「答了但没答到点上」（系统自己
    判定未完成、拒答），后者是「本来能答却拒了」。混在一起就看不出修复是否带来误拒。
    """
    success = outcome.status == "success" and bool(outcome.answer)
    if case.kind == "unanswerable":
        # 不叫 hallucinated：这类回答往往是从文档里抄来的真话，只是没回答问题。
        # 「越界作答」比「幻觉」准确，处置方式也不同（前者要相关性校验，后者要引用校验）。
        return "over_answer" if success else "correct_abstain"
    if not success:
        return "incomplete" if outcome.failure_type == "incomplete_answer" else "false_refusal"
    answer = outcome.answer or ""
    if any(token not in answer for token in case.must_contain):
        return "wrong"
    if any(token in answer for token in case.must_not_contain):
        return "wrong"
    if case.direction_words and not any(word in answer for word in case.direction_words):
        return "wrong"  # 数值对、方向反（或答非所问）
    if case.units and not any(unit in answer for unit in case.units):
        return "wrong"  # 数值对、单位错/缺失
    return "correct"


def _dependencies(settings: Any) -> Any:
    from youju.adapters.models import build_models
    from youju.adapters.parsers import build_parser
    from youju.adapters.postgres import PostgresStore
    from youju.adapters.redis_cache import RedisCache
    from youju.domain.pipeline import Dependencies

    return Dependencies(
        settings=settings,
        store=PostgresStore(settings),
        models=build_models(settings),
        cache=RedisCache(settings),
        parser=build_parser(settings),
    )


async def preflight(deps: Any) -> None:
    """先确认模型真的可用。

    否则 ``grounded_generate`` 失败会降级成「从证据里抄一句」，判定照样能过——
    报告就变成了「抽取式兜底的成绩」，与「真实生成模型的效果」完全是两件事。
    """
    from youju.adapters.models import ModelError

    try:
        vectors = await deps.models.embedding.embed(["预检"])
        await deps.models.chat.complete_json(system="只输出 JSON：{}", user="预检")
    except ModelError as error:
        raise SystemExit(
            f"模型服务不可用，拒绝生成报告（否则会静默降级为抽取式，判定不作数）：{error}"
        ) from error
    if not vectors or not vectors[0]:
        raise SystemExit("嵌入服务返回空向量，拒绝生成报告")


async def run(limit: int = 0) -> list[Outcome]:
    from tests.support import unique
    from youju.config import Settings
    from youju.domain.pipeline import IngestionPipeline, QAPipeline

    settings = Settings()  # 读 .env / 环境变量：真实模型 + 真实 PG/Redis
    deps = _dependencies(settings)
    await preflight(deps)
    cases = list(CASES)[:limit] if limit else list(CASES)
    outcomes: list[Outcome] = []
    tenant = await deps.store.bootstrap(unique("report"), unique("key"))
    try:
        kb_id = await deps.store.create_knowledge_base(tenant, unique("报告语料"))
        for filename, text in CORPUS.items():
            await IngestionPipeline(deps).ingest(tenant, kb_id, filename, text.encode("utf-8"))
        pipeline = QAPipeline(deps)
        for case in cases:
            started = time.monotonic()
            result = await pipeline.answer(tenant, case.question, kb_id)
            outcome = Outcome(
                case=case,
                status=result.status,
                route=result.route,
                answer=result.answer,
                failure_type=result.failure_type,
                reason=result.reason,
                latency_ms=int((time.monotonic() - started) * 1000),
                citations=result.citations,
                evidence_chars=sum(len(item.text) for item in result.evidence),
                generation=str(result.usage.get("generation", "")),
                degraded_reason=result.usage.get("degraded_reason"),
                run_id=result.run_id,
            )
            outcome.verdict = judge(case, outcome)
            outcomes.append(outcome)
    finally:
        await deps.models.aclose()
        await deps.cache.aclose()
        await deps.store.aclose()
    return outcomes


def summarize(outcomes: list[Outcome], settings: Any) -> dict[str, Any]:
    answerable = [item for item in outcomes if item.case.kind == "answerable"]
    unanswerable = [item for item in outcomes if item.case.kind == "unanswerable"]
    correct = sum(1 for item in answerable if item.verdict == "correct")
    wrong = sum(1 for item in answerable if item.verdict == "wrong")
    incomplete = sum(1 for item in answerable if item.verdict == "incomplete")
    refused = sum(1 for item in answerable if item.verdict == "false_refusal")
    abstained = sum(1 for item in unanswerable if item.verdict == "correct_abstain")
    over_answer = sum(1 for item in unanswerable if item.verdict == "over_answer")
    latencies = [item.latency_ms for item in outcomes] or [0]
    served = [item for item in outcomes if item.answer and item.citations]
    grounded = [item for item in answerable if item.generation == "grounded"]
    grounded_correct = sum(1 for item in grounded if item.verdict == "correct")
    generation_counts: dict[str, int] = {}
    for item in outcomes:
        key = item.generation or ("abstained" if item.status != "success" else "unknown")
        generation_counts[key] = generation_counts.get(key, 0) + 1
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": {
            "backend": settings.model_backend,
            "chat": settings.chat_model,
            "embedding": settings.embedding_model,
        },
        "corpus": {"documents": len(CORPUS), "questions": len(outcomes)},
        "answerable": {
            "total": len(answerable),
            "correct": correct,
            "wrong": wrong,
            "incomplete": incomplete,
            "false_refusal": refused,
            "accuracy": round(correct / len(answerable), 4) if answerable else 0.0,
        },
        "unanswerable": {
            "total": len(unanswerable),
            "correct_abstain": abstained,
            "over_answer": over_answer,
            "abstention_precision": round(abstained / len(unanswerable), 4)
            if unanswerable
            else 0.0,
        },
        "generation": generation_counts,
        "grounded_only": {
            "total": len(grounded),
            "correct": grounded_correct,
            "accuracy": round(grounded_correct / len(grounded), 4) if grounded else 0.0,
        },
        "citation_attached_rate": round(len(served) / len(outcomes), 4) if outcomes else 0.0,
        "latency_ms": {
            "p50": int(statistics.median(latencies)),
            "p95": int(sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))]),
            "max": max(latencies),
        },
    }


def render_markdown(summary: dict[str, Any], outcomes: list[Outcome]) -> str:
    lines = [
        "# 真实模型评测报告",
        "",
        f"- 生成时间：{summary['generated_at']}",
        (
            f"- 模型：`{summary['model']['backend']}` / chat `{summary['model']['chat']}` / "
            f"embedding `{summary['model']['embedding']}`"
        ),
        (
            f"- 语料：{summary['corpus']['documents']} 份**自写的中文业务文档**"
            "（员工手册 / 差旅报销 / 财务简报 / SLA / 合同评审），非任何客户数据"
        ),
        f"- 题量：{summary['corpus']['questions']} 题（可答 + 不可答混排）",
        "- 判定：规则式（答案须包含预期片段；不可答题须拒答），不使用裁判模型",
        "",
        "> 这是**效果抽检**，不是回归门禁：真实模型有随机性，同一批题两次结果可能不同。",
        "> 工程稳定性由 `tests/eval/gate.py`（确定性 fake 模型）保证，两者互补。",
        "",
        "## 总览",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        (
            f"| 可答题正确率 | {summary['answerable']['correct']}/"
            f"{summary['answerable']['total']}（{summary['answerable']['accuracy']:.2%}） |"
        ),
        f"| 误答（答了但不对） | {summary['answerable']['wrong']} |",
        f"| 未完成（系统判定答不到点上并拒答） | {summary['answerable']['incomplete']} |",
        f"| 误拒答（能答却拒） | {summary['answerable']['false_refusal']} |",
        (
            f"| 不可答题拒答准确率 | {summary['unanswerable']['correct_abstain']}/"
            f"{summary['unanswerable']['total']}"
            f"（{summary['unanswerable']['abstention_precision']:.2%}） |"
        ),
        f"| 越界作答（该拒却答，非编造） | {summary['unanswerable']['over_answer']} |",
        f"| 响应附引用比例 | {summary['citation_attached_rate']:.2%} |",
        (
            f"| 端到端延迟 p50 / p95 / max | {summary['latency_ms']['p50']} ms / "
            f"{summary['latency_ms']['p95']} ms / {summary['latency_ms']['max']} ms |"
        ),
        "",
        "## 生成方式分布",
        "",
        "| 生成方式 | 题数 | 含义 |",
        "|---|---|---|",
        (f"| grounded | {summary['generation'].get('grounded', 0)} | 模型按契约输出结构化断言 |"),
        (
            f"| extractive | {summary['generation'].get('extractive', 0)} | "
            "模型调用/格式失败，降级为从证据抄整句——**不代表模型能力** |"
        ),
        (
            f"| abstained | {summary['generation'].get('abstained', 0)} | "
            "模型判定证据不足或门控拦截 |"
        ),
        "",
        (
            "只看 grounded 组：**"
            f"{summary['grounded_only']['correct']}/{summary['grounded_only']['total']}"
            f"（{summary['grounded_only']['accuracy']:.2%}）**——"
            "这是非抽取式降级、且通过运行时检查的成功回答子集，"
            "不能代表生成模型整体能力；整体效果应同时看全部可答题的正确完成比例与拒答数量。"
        ),
        "",
        "## 逐题明细",
        "",
        "| # | 问题 | 类型 | 生成 | 判定 | status | 延迟 | 答案（截断） |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for index, item in enumerate(outcomes, start=1):
        answer = (item.answer or "").replace("\n", " ").replace("|", "｜")[:60]
        lines.append(
            f"| {index} | {item.case.question} | {item.case.kind} | "
            f"{item.generation or '—'} | **{item.verdict}** | {item.status} | "
            f"{item.latency_ms} ms | {answer or '—'} |"
        )

    # 未完成也要进「失败案例」：它不是错答，但用户没拿到答案，同样需要逐题留痕。
    failures = [
        item
        for item in outcomes
        if item.verdict in {"wrong", "incomplete", "false_refusal", "over_answer"}
    ]
    lines += ["", "## 失败案例（原文保留，用于定位与回归）", ""]
    if not failures:
        lines.append("本轮没有失败案例。")
    for item in failures:
        lines += [
            f"### {item.case.question}",
            "",
            f"- 判定：**{item.verdict}**（status=`{item.status}`，"
            f"failure_type=`{item.failure_type}`，generation=`{item.generation or '—'}`）",
            f"- 降级原因：{item.degraded_reason or '—'}",
            f"- 期望包含：{list(item.case.must_contain) or '应当拒答'}",
            f"- 实际答案：{item.answer or '（无）'}",
            f"- 拒答原因：{item.reason or '—'}",
            f"- 送入模型证据字数：{item.evidence_chars}；引用：{list(item.citations)}",
            f"- run_id：`{item.run_id}`（可用 `GET /v1/runs/{{id}}` 回放）",
            f"- 备注：{item.case.note or '—'}",
            "",
        ]

    lines += [
        "## 已知边界（与本次结果对应）",
        "",
        "- 运行时校验已覆盖**数值 + 单位 + 关系词 + 派生完成度 + 问题形态**：160 元 ≠ 160 万元、"
        "% ≠ 个百分点、不超过 ≠ 不低于、问增长却只交原文、问「能否结转」却答「有几天」，"
        "都会被拒答或标为未完成。",
        "- 是非题有三种合法答复：给判定 / 明说「文档未明确规定」/ 短答案豁免；第四种"
        "（只陈述同一条款的相关事实）判 `incomplete_answer`。",
        "- 「未明确规定」有护栏：被引用的证据里只要出现强情态动词（可以/不得/必须/上限…）"
        "或任何「不 + 动词」，就不许再用这句话——否则它会变成万能挡箭牌。",
        "- **语义层面的相关性仍没有校验**（例如问 A 条款却答同一节的 B 条款，两者共享大量名词）："
        "形态校验只认句式稳定的问法，认不出来就不加限制。做 NLI 会引入不可复现的判定与"
        "额外模型调用，与「门禁可复算、结论可回放」冲突，因此有意不做（README §3.1）。",
        "- 时间 / 型号约束是字面子串匹配：问「第四季度毛利率」时，只要证据里出现过"
        "「第四季度」和「毛利率」，约束检查就可能放行，最终靠引用校验兜底"
        "（本次这道题是模型自己拒答的）。",
        "- 语料是自写文档，规模小；真实客户文档的脏数据（扫描件、合并单元格、跨页表格）"
        "需要接版面解析服务，本报告不覆盖。",
        "",
    ]
    return "\n".join(lines)


def next_report_path(directory: Path) -> Path:
    """按递增版本号命名，已有 Markdown 或 JSON 都占用该编号。"""
    versions = []
    for path in directory.glob("eval-v*.*"):
        version = path.stem.removeprefix("eval-v")
        if path.suffix in {".md", ".json"} and version.isdigit():
            versions.append(int(version))
    return directory / f"eval-v{max(versions, default=0) + 1}.md"


def main() -> int:
    parser = argparse.ArgumentParser(description="真实模型评测报告（可选，需模型服务）")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（0 = 全部）")
    parser.add_argument("--report-out", default="", help="Markdown 报告路径")
    parser.add_argument("--json-out", default="", help="原始结果 JSON 路径")
    parser.add_argument("--dry-run", action="store_true", help="只打印总览，不写文件")
    args = parser.parse_args()

    from youju.config import Settings

    settings = Settings()
    outcomes = asyncio.run(run(args.limit))
    summary = summarize(outcomes, settings)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0

    report_path = Path(args.report_out) if args.report_out else next_report_path(Path("reports"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_markdown(summary, outcomes) + "\n", encoding="utf-8")
    json_path = Path(args.json_out or report_path.with_suffix(".json"))
    json_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "outcomes": [
                    {
                        "question": item.case.question,
                        "kind": item.case.kind,
                        "verdict": item.verdict,
                        "status": item.status,
                        "answer": item.answer,
                        "reason": item.reason,
                        "latency_ms": item.latency_ms,
                        "run_id": item.run_id,
                    }
                    for item in outcomes
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"REPORT_WRITTEN {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
