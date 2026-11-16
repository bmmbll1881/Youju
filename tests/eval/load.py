"""生产配置部署的真实 HTTP 负载抽检：冷查询与热缓存分开，不用 fake 模型。

仅访问 --base-url；API Key 从 YOUJU_LOAD_API_KEY 读取，不写入报告。
每个冷请求使用唯一问题后缀，确保不会把热缓存吞吐当作模型容量。
默认 1/2 并发、小样本，不能推导生产容量或稳定 p99。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import subprocess
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx

DOCUMENT = "差旅结束后须在 24 小时内提交报销单。\n一线城市住宿每晚上限 600 元。\n"
QUESTIONS = (("差旅结束后多久内要提交报销单？", "24"), ("一线城市住宿每晚上限是多少？", "600"))


def percentile(values: list[float], fraction: float) -> float:
    """nearest-rank，保留样本量；小样本 p95 往往等于 max。"""
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)] if values else 0.0


async def run(args: argparse.Namespace) -> dict:
    key = os.environ["YOUJU_LOAD_API_KEY"]
    run_tag = uuid.uuid4().hex
    async with httpx.AsyncClient(
        base_url=args.base_url,
        headers={"X-API-Key": key},
        timeout=args.timeout,
        limits=httpx.Limits(max_connections=max(args.concurrency) + 2),
    ) as client:
        ready = await client.get("/health/ready")
        ready.raise_for_status()
        created = await client.post("/v1/knowledge-bases", json={"name": "load-" + run_tag})
        created.raise_for_status()
        kb_id = created.json()["knowledge_base_id"]
        upload = await client.post(
            f"/v1/knowledge-bases/{kb_id}/documents",
            files={"file": ("travel.md", DOCUMENT.encode(), "text/markdown")},
        )
        upload.raise_for_status()

        async def ask(index: int, *, cold: bool, phase: str) -> dict:
            question, expected = QUESTIONS[index % len(QUESTIONS)]
            if cold:
                question += f"（请求编号 {run_tag}-{phase}-{index}）"
            started = time.perf_counter()
            try:
                response = await client.post(
                    "/v1/query",
                    json={"question": question, "knowledge_base_id": kb_id},
                )
                elapsed = time.perf_counter() - started
                body = response.json() if response.status_code == 200 else {}
                usage = body.get("usage", {})
                return {
                    "http": response.status_code,
                    "seconds": round(elapsed, 4),
                    "status": body.get("status", "http_error"),
                    "failure_type": body.get("failure_type"),
                    "generation": usage.get("generation"),
                    "cache": usage.get("cache"),
                    "correct": body.get("status") == "success"
                    and expected in (body.get("answer") or "")
                    and bool(body.get("evidence")),
                }
            except (httpx.HTTPError, ValueError) as error:
                return {
                    "http": 0,
                    "seconds": round(time.perf_counter() - started, 4),
                    "status": type(error).__name__,
                    "correct": False,
                }

        phases = []
        for concurrency in args.concurrency:
            semaphore = asyncio.Semaphore(concurrency)

            async def bounded(index: int, *, cold: bool, phase: str, limiter=semaphore) -> dict:
                async with limiter:
                    return await ask(index, cold=cold, phase=phase)

            for cold in (True, False):
                phase = f"{'cold' if cold else 'warm'}-c{concurrency}"
                if not cold:
                    priming = [await ask(i, cold=False, phase=phase) for i in range(len(QUESTIONS))]
                    if not all(row["correct"] for row in priming):
                        raise RuntimeError(f"缓存预热未正确作答：{priming}")
                started = time.perf_counter()
                rows = await asyncio.gather(
                    *[bounded(i, cold=cold, phase=phase) for i in range(args.requests)]
                )
                elapsed = time.perf_counter() - started
                latencies = [row["seconds"] for row in rows]
                errors = sum(row["http"] != 200 for row in rows)
                correct = sum(row["correct"] for row in rows)
                hits = sum(row.get("cache") == "hit" for row in rows)
                grounded = sum(row.get("generation") == "grounded" for row in rows)
                passed = (
                    errors / len(rows) <= args.max_error_rate
                    and correct / len(rows) >= args.min_correct_rate
                    and percentile(latencies, 0.95) <= args.max_p95
                    and (hits == 0 and grounded == len(rows) if cold else hits == len(rows))
                )
                phases.append(
                    {
                        "phase": phase,
                        "concurrency": concurrency,
                        "requests": len(rows),
                        "elapsed_seconds": round(elapsed, 4),
                        "rps": round(len(rows) / elapsed, 4),
                        "p50_seconds": percentile(latencies, 0.5),
                        "p95_seconds": percentile(latencies, 0.95),
                        "max_seconds": max(latencies),
                        "http_errors": errors,
                        "correct": correct,
                        "cache_hits": hits,
                        "grounded": grounded,
                        "statuses": dict(Counter(r["status"] for r in rows)),
                        "passed": passed,
                        "rows": rows,
                    }
                )
                print(json.dumps({k: v for k, v in phases[-1].items() if k != "rows"}), flush=True)
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "run_tag": run_tag,
            "deployment": args.deployment,
            "model": args.model,
            "hardware": args.hardware,
            "client_platform": platform.platform(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "workload": "closed-loop HTTP; 1 document / 2 factual questions; no think controls",
            "limits": (
                "小样本本机生产配置抽检，非真实客户流量，非长稳或容量认证；不含上传与预热耗时。"
            ),
            "budgets": {
                "max_error_rate": args.max_error_rate,
                "min_correct_rate": args.min_correct_rate,
                "max_p95_seconds": args.max_p95,
            },
            "phases": phases,
            "passed": all(p["passed"] for p in phases),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--deployment", required=True, help="部署模式与配置说明，不含密钥")
    parser.add_argument("--model", required=True)
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--concurrency", default="1,2")
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--max-p95", type=float, default=120)
    parser.add_argument("--max-error-rate", type=float, default=0)
    parser.add_argument("--min-correct-rate", type=float, default=0.9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.concurrency = [int(value) for value in args.concurrency.split(",")]
    if args.requests < 1 or not args.concurrency or min(args.concurrency) < 1:
        parser.error("requests 与 concurrency 必须为正整数")
    if not (0 <= args.max_error_rate <= 1 and 0 <= args.min_correct_rate <= 1):
        parser.error("比例必须位于 [0,1]")
    report = asyncio.run(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
