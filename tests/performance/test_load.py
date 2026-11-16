"""可选真实部署负载验收；默认不调用外部模型。实现复用 tests.eval.load。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from tests.eval.load import run

pytestmark = [
    pytest.mark.performance,
    pytest.mark.skipif(not os.getenv("YOUJU_LOAD_BASE_URL"), reason="未指定真实负载测试地址"),
]


async def test_real_deployment_meets_explicit_load_budgets(tmp_path):
    args = argparse.Namespace(
        base_url=os.environ["YOUJU_LOAD_BASE_URL"],
        deployment=os.environ["YOUJU_LOAD_DEPLOYMENT"],
        model=os.environ["YOUJU_LOAD_MODEL"],
        hardware=os.environ["YOUJU_LOAD_HARDWARE"],
        concurrency=[int(n) for n in os.getenv("YOUJU_LOAD_CONCURRENCY", "1,2").split(",")],
        requests=int(os.getenv("YOUJU_LOAD_REQUESTS", "4")),
        timeout=240.0,
        max_p95=float(os.getenv("YOUJU_LOAD_MAX_P95", "120")),
        max_error_rate=0.0,
        min_correct_rate=0.9,
    )
    report = await run(args)
    output = Path(os.getenv("YOUJU_LOAD_OUTPUT", str(tmp_path / "load.json")))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert report["passed"], report["phases"]
