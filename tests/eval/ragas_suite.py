"""可选评测：用 Ragas 复核「忠诚度」这一类生成侧指标。

为什么这件事要单独一个入口，而不是塞进 CI 门禁：

* Ragas 的 faithfulness / context precision / context recall 都需要**裁判模型**做判断，
  而 CI 里没有裁判（也不该为一条断言付 API 费用）；它的结论是「模型判断」，
  不适合当阻塞式门禁。
* 确定性口径（引用可解析、数字在原文、属性↔数字绑定）已经由
  ``tests/eval/metrics.py`` 的 ``faithfulness`` 在 CI 里守着，
  这里是用外部框架做**交叉验证**：两套口径对不上，说明其中一套有问题。

用法（需要 OpenAI 兼容的裁判端点，可用 Ollama 本地充当）::

    # 本地 Ollama 当裁判，跑 3 条用例
    uv run --extra eval python -m tests.eval.ragas_suite --limit 3

    # 生产网关当裁判
    YOUJU_EVAL_JUDGE_BASE_URL=https://gateway.internal/v1 \\
    YOUJU_EVAL_JUDGE_API_KEY=... YOUJU_EVAL_JUDGE_MODEL=qwen3-72b \\
    uv run --extra eval python -m tests.eval.ragas_suite --limit 20

不装 ``eval`` extra 时，本模块会直接给出提示并以 2 退出，不影响主流程。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from typing import Any

from tests.e2e.golden import build_golden

DEFAULT_JUDGE_BASE_URL = os.getenv("YOUJU_EVAL_JUDGE_BASE_URL", "http://localhost:11434/v1")
DEFAULT_JUDGE_API_KEY = os.getenv("YOUJU_EVAL_JUDGE_API_KEY", "ollama")
DEFAULT_JUDGE_MODEL = os.getenv("YOUJU_EVAL_JUDGE_MODEL", os.getenv("YOUJU_CHAT_MODEL", "qwen3:4b"))


def _require_ragas() -> Any:
    try:
        import ragas  # noqa: F401
    except ImportError as error:  # pragma: no cover - 取决于是否装了 extra
        raise SystemExit(
            "未安装评测依赖：请执行 `uv sync --extra eval` 或 `uv pip install ragas`。\n"
            f"（原始错误：{error}）"
        ) from error
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import llm_factory
    from ragas.metrics._context_precision import LLMContextPrecisionWithReference
    from ragas.metrics._context_recall import LLMContextRecall
    from ragas.metrics._faithfulness import Faithfulness

    return (
        EvaluationDataset,
        evaluate,
        llm_factory,
        (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
        ),
    )


def _judge(factory: Any, *, base_url: str, api_key: str, model: str) -> Any:
    """裁判模型走 OpenAI 兼容端点；本地 Ollama 的 ``/v1`` 也满足。

    ``max_tokens`` 必须显式给大一点：Ragas 的 NLI 判定要输出逐条 statement 的 JSON，
    默认上限会把输出截断成半截 JSON，报 ``IncompleteOutputException``（实测 qwen3:4b 踩过）。
    """
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=180.0, max_retries=1)
    return factory(model, provider="openai", client=client, max_tokens=2048)


def _settings() -> Any:
    """显式配了库就连显式库；否则退回本机联调用的测试库（55432）。"""
    from tests.support import make_settings
    from youju.config import Settings

    if os.getenv("YOUJU_DATABASE_URL") or os.getenv("DATABASE_URL"):
        return Settings()
    return make_settings(environment="dev")


async def collect_samples(limit: int) -> list[dict[str, Any]]:
    """用**真实**模型跑一遍链路，把答案与证据收集成 Ragas 需要的样本。"""
    from tests.support import unique
    from youju.adapters.models import build_models
    from youju.adapters.parsers import build_parser
    from youju.adapters.postgres import PostgresStore
    from youju.adapters.redis_cache import RedisCache
    from youju.domain.pipeline import Dependencies, IngestionPipeline, QAPipeline

    settings = _settings()
    store = PostgresStore(settings)
    cache = RedisCache(settings)
    models = build_models(settings)
    deps = Dependencies(
        settings=settings,
        store=store,
        models=models,
        cache=cache,
        parser=build_parser(settings),
    )
    golden = build_golden()
    samples: list[dict[str, Any]] = []
    tenant = await store.bootstrap(unique("ragas"), unique("key"))
    try:
        for spec in golden["knowledge_bases"]:
            if len(samples) >= limit:
                break
            kb_id = await store.create_knowledge_base(tenant, unique(spec["name"]))
            for document in spec["documents"]:
                await IngestionPipeline(deps).ingest(
                    tenant, kb_id, document["filename"], document["content"].encode("utf-8")
                )
            for case in golden["cases"]:
                if len(samples) >= limit:
                    break
                if case["kb"] != spec["name"] or case["kind"] != "answer":
                    continue
                result = await QAPipeline(deps).answer(tenant, str(case["question"]), kb_id)
                if result.status != "success" or not result.answer:
                    continue
                samples.append(
                    {
                        "user_input": str(case["question"]),
                        "response": result.answer,
                        "retrieved_contexts": [item.text for item in result.evidence],
                        "reference": (
                            f"{str(case['question']).rstrip('？?')}为 {case['gold_value']}。"
                        ),
                    }
                )
    finally:
        await models.aclose()
        await cache.aclose()
        await store.aclose()
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Ragas 交叉验证：忠诚度 / 上下文精度 / 上下文召回")
    parser.add_argument("--limit", type=int, default=3, help="取样条数（默认 3，跑真实模型较慢）")
    parser.add_argument("--json-out", default="", help="结果写入指定 JSON")
    parser.add_argument("--judge-base-url", default=DEFAULT_JUDGE_BASE_URL)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument(
        "--judge-api-key",
        default=DEFAULT_JUDGE_API_KEY,
        help="裁判端点凭据；也可用 YOUJU_EVAL_JUDGE_API_KEY",
    )
    args = parser.parse_args()

    dataset_type, evaluate, llm_factory, metric_types = _require_ragas()
    samples = asyncio.run(collect_samples(args.limit))
    if not samples:
        print("没有取到可评测的样本：模型未就绪或问答全部拒答")
        return 1

    judge = _judge(
        llm_factory,
        base_url=args.judge_base_url,
        api_key=args.judge_api_key,
        model=args.judge_model,
    )
    metrics = [metric_type(llm=judge) for metric_type in metric_types]
    dataset = dataset_type.from_list(samples)
    result = evaluate(dataset=dataset, metrics=metrics, show_progress=False)
    frame = result.to_pandas()
    metric_names = [metric_type().name for metric_type in metric_types]
    payload = {
        "judge": {"base_url": args.judge_base_url, "model": args.judge_model},
        "samples": len(samples),
        "metrics": {
            name: round(float(frame[name].mean()), 4) for name in metric_names if name in frame
        },
        "per_sample": [
            {"user_input": row["user_input"], **{name: row.get(name) for name in metric_names}}
            for row in frame.to_dict("records")
        ],
        "tokens": result.total_tokens() if callable(result.total_tokens) else result.total_tokens,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    failed = [name for name, value in payload["metrics"].items() if math.isnan(value)]
    if failed:
        # NaN = 裁判在每条样本上都失败（典型原因：输出被 max_tokens 截断、端点不返回合法 JSON）。
        # 不能把 NaN 当成「分数」，否则交叉验证就变成自欺欺人。
        print(
            f"裁判不可用：{failed} 全部为 NaN。请换更强的裁判模型"
            "（思考型小模型会把输出预算耗在推理上），或提高 --judge 端点上限。",
            file=sys.stderr,
        )
        return 3
    if args.json_out:
        from pathlib import Path

        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
