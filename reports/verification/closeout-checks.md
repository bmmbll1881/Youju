# 冻结基线验收记录（2026-12-02）

基线提交：`cfc48ff6f5ee9bcf0ecef2b7b611a3f550e3fffb`（源码与测试最新代码提交：`5251741a27a38da757044f767bc0793916d015fa`）。本机执行，使用真实 PostgreSQL/pgvector 与 Redis 及确定性模型替身；真实托管模型 20 题抽检见 [eval-qwen3.7-flash.md](../samples/eval-qwen3.7-flash.md)。

## uv run python --version

```text
Python 3.13.14
exit_code=0; expected=0
```

## uv lock --check

```text
Resolved 155 packages in 1ms
exit_code=0; expected=0
```

## uv run ruff check .

```text
All checks passed!
exit_code=0; expected=0
```

## uv run ruff format --check .

```text
69 files already formatted
exit_code=0; expected=0
```

## uv run mypy src/youju

```text
Success: no issues found in 19 source files
exit_code=0; expected=0
```

## uv run pytest tests -q -m "not live" --cov=youju --cov-report=term --cov-fail-under=85

```text
.................................................................s...... [ 24%]
........................................................................ [ 49%]
........................................................................ [ 73%]
........................................................................ [ 98%]
.....                                                                    [100%]
=============================== tests coverage ================================
______________ coverage: platform win32, python 3.13.14-final-0 _______________

Name                                Stmts   Miss  Cover
-------------------------------------------------------
src\youju\__init__.py                   1      0   100%
src\youju\adapters\__init__.py          0      0   100%
src\youju\adapters\models.py          154      5    97%
src\youju\adapters\parsers.py         160     25    84%
src\youju\adapters\postgres.py        328     20    94%
src\youju\adapters\redis_cache.py      31      0   100%
src\youju\api\__init__.py               0      0   100%
src\youju\api\app.py                   63     28    56%
src\youju\api\deps.py                  23      1    96%
src\youju\api\routes.py                78      9    88%
src\youju\api\schemas.py               44      0   100%
src\youju\config.py                    72      1    99%
src\youju\domain\__init__.py            0      0   100%
src\youju\domain\pipeline.py          227      8    96%
src\youju\domain\retrieval.py          58      0   100%
src\youju\domain\traceability.py      490     15    97%
src\youju\mcp_server.py                37     12    68%
src\youju\observability.py             36      5    86%
src\youju\ports.py                    151      0   100%
-------------------------------------------------------
TOTAL                                1953    129    93%
Required test coverage of 85% reached. Total coverage: 93.39%
=========================== short test summary info ===========================
SKIPPED [1] tests\performance\test_load.py:20: 未指定真实负载测试地址
292 passed, 1 skipped, 1 deselected in 24.91s
exit_code=0; expected=0
```

## uv run pytest tests/unit -q

```text
........................................................................ [ 31%]
........................................................................ [ 63%]
........................................................................ [ 95%]
...........                                                              [100%]
227 passed in 1.87s
exit_code=0; expected=0
```

## uv run --locked pytest tests/e2e/test_traceability_flow.py tests/e2e/test_incomplete_answer.py tests/e2e/test_document_lifecycle.py -q

```text
...................                                                      [100%]
19 passed in 5.77s
exit_code=0; expected=0
```

## uv run python -m tests.eval.gate --enforce --json-out reports/verification/closeout-eval.json

```text
.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
  from starlette.testclient import TestClient as TestClient  # noqa
{
  "degraded": false,
  "rewrite": false,
  "case_count": 84,
  "kb_count": 4,
  "metrics": {
    "recall_at_5": 1.0,
    "ndcg_at_5": 0.913129,
    "lexical_hit_rate": 1.0,
    "faithfulness": 0.953125,
    "citation_support_rate": 0.953125,
    "hallucination_rate": 0.0,
    "abstention_precision": 1.0
  }
}
GATE_PASSED
exit_code=0; expected=0
```

## uv run python -m tests.eval.gate --degrade --enforce --json-out reports/verification/closeout-degraded.json

```text
.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
  from starlette.testclient import TestClient as TestClient  # noqa
{
  "degraded": true,
  "rewrite": false,
  "case_count": 84,
  "kb_count": 4,
  "metrics": {
    "recall_at_5": 0.734375,
    "ndcg_at_5": 0.443831,
    "lexical_hit_rate": 0.0,
    "faithfulness": 0.0,
    "citation_support_rate": 0.0,
    "hallucination_rate": 0.0,
    "abstention_precision": 1.0
  }
}
GATE_BLOCKED:
  - recall_at_5 退化：0.7344 < 1.0000 - 0.005
  - ndcg_at_5 退化：0.4438 < 0.9131 - 0.005
  - lexical_hit_rate 退化：0.0000 < 1.0000 - 0.005
  - faithfulness 退化：0.0000 < 0.9531 - 0.005
  - citation_support_rate 退化：0.0000 < 0.9531 - 0.005
exit_code=1; expected=non-zero
```

## uv run --locked python -m scripts.demo_release --out reports/demo/traceability.json

```text
.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
  from starlette.testclient import TestClient as TestClient  # noqa
DEMO_PASSED: normal / incomplete interception / failed update with uncached old answer
Evidence: reports\demo\traceability.json
exit_code=0; expected=0
```
