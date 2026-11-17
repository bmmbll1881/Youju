# 收尾验证 2026-11-16

> 文件路径、标签与实验资源标识已规范为版本编号；测量日期、退出码、提交号与指标保持原样。这是原始记录的标识规范化副本，不代表重新执行。

实现提交：`fb94e124603524db18327b1b6f43b5ec1e557412`。本机执行；真实模型效果与负载沿用历史报告，未重新测量。

## uv run python --version

```text
Python 3.13.14
exit_code=0; expected=0
```

## uv lock --check

```text
Resolved 144 packages in 2ms
exit_code=0; expected=0
```

## uv run ruff check .

```text
All checks passed!
exit_code=0; expected=0
```

## uv run ruff format --check .

```text
66 files already formatted
exit_code=0; expected=0
```

## uv run mypy src/youju

```text
Success: no issues found in 18 source files
exit_code=0; expected=0
```

## uv run pytest tests -q -m "not live" --cov=youju --cov-report=term --cov-fail-under=85

```text
.....................................................................s.. [ 33%]
........................................................................ [ 67%]
.....................................................................    [100%]
=============================== tests coverage ================================
______________ coverage: platform win32, python 3.13.14-final-0 _______________

Name                                Stmts   Miss  Cover
-------------------------------------------------------
src\youju\__init__.py                   1      0   100%
src\youju\adapters\__init__.py          0      0   100%
src\youju\adapters\models.py          145      5    97%
src\youju\adapters\parsers.py         160     25    84%
src\youju\adapters\postgres.py        325     19    94%
src\youju\adapters\redis_cache.py      31      0   100%
src\youju\api\__init__.py               0      0   100%
src\youju\api\app.py                   62     28    55%
src\youju\api\deps.py                  23      1    96%
src\youju\api\routes.py                78      9    88%
src\youju\api\schemas.py               44      0   100%
src\youju\config.py                    70      1    99%
src\youju\domain\__init__.py            0      0   100%
src\youju\domain\pipeline.py          218      9    96%
src\youju\domain\retrieval.py          58      0   100%
src\youju\domain\traceability.py      385     13    97%
src\youju\observability.py             36      5    86%
src\youju\ports.py                    142      0   100%
-------------------------------------------------------
TOTAL                                1778    115    94%
Required test coverage of 85% reached. Total coverage: 93.53%
=========================== short test summary info ===========================
SKIPPED [1] tests\performance\test_load.py:20: 未指定真实负载测试地址
212 passed, 1 skipped, 1 deselected in 21.54s
exit_code=0; expected=0
```

## uv run python -m tests.eval.gate --enforce --json-out reports/verification/closeout-eval-v1.json

```text
E:\PycharmProjects\traceable-kb-qa\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
  from starlette.testclient import TestClient as TestClient  # noqa
{
  "degraded": false,
  "rewrite": false,
  "case_count": 80,
  "kb_count": 4,
  "metrics": {
    "recall_at_5": 1.0,
    "ndcg_at_5": 0.894745,
    "lexical_hit_rate": 1.0,
    "faithfulness": 0.9375,
    "citation_support_rate": 0.9375,
    "hallucination_rate": 0.0,
    "abstention_precision": 1.0
  }
}
GATE_PASSED
exit_code=0; expected=0
```

## uv run python -m tests.eval.gate --degrade --enforce --json-out reports/verification/closeout-degraded-v1.json

```text
E:\PycharmProjects\traceable-kb-qa\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
  from starlette.testclient import TestClient as TestClient  # noqa
{
  "degraded": true,
  "rewrite": false,
  "case_count": 80,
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
  - ndcg_at_5 退化：0.4438 < 0.8947 - 0.005
  - lexical_hit_rate 退化：0.0000 < 1.0000 - 0.005
  - faithfulness 退化：0.0000 < 0.9375 - 0.005
  - citation_support_rate 退化：0.0000 < 0.9375 - 0.005
exit_code=1; expected=1
```

## uv run python -m scripts.demo_release --out reports/samples/demo-v1.json

```text
E:\PycharmProjects\traceable-kb-qa\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
  from starlette.testclient import TestClient as TestClient  # noqa
DEMO_PASSED: normal / incomplete interception / failed update with uncached old answer
Evidence: reports\samples\demo-v1.json
exit_code=0; expected=0
```

## git diff --check

```text

exit_code=0; expected=0
```
