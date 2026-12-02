# 有据 Youju｜演示与复现

[项目首页](../README.md) · [环境准备](../README.md#本地运行) · [复现命令](#在-powershell-复现)

## 快速预览

- **从答案回到原文**。询问第三季度营业收入，得到「100 万元 [S1]」，可核对文件、原文字符位置和当次运行。
- **文档更新失败**。注入嵌入错误后，用另一个未缓存的问题查询，仍能取得旧版本的原文。

[三幕输出](../reports/demo/traceability.json) · [冻结样例](../reports/samples/demo-v1.json)

## 现场顺序

1. 询问第三季度营业收入，取得“100 万元 [S1]”。展开证据中的原文、文件名和字符位置，按文档 ID 取得原件并验证 SHA256。用 `run_id` 回查原答案和证据。对同一问题重复查询，缓存命中时也能回查独立运行。
2. 询问季度变化，故障夹具只列出两期原文数字，未回答差值。服务输出 `incomplete_answer`，答案字段为空，保留可回查的运行 ID。
3. 注入嵌入错误让同名文档更新失败。换一个未缓存的问法，仍能从旧版本取到 100 万元的原文。核对缓存代数和已发布文档未随失败改变。

[三幕输出](../reports/demo/traceability.json) · [冻结版本原始演示](../reports/samples/demo-v1.json)

## 在 PowerShell 复现

使用已经迁移的专用 PostgreSQL/pgvector 库、受限应用角色和独立 Redis 测试实例或逻辑库。按自己的测试环境设置 `YOUJU_TEST_DATABASE_URL` 和 `YOUJU_TEST_REDIS_URL`。默认地址为 `127.0.0.1:55432/youju` 和 `127.0.0.1:56379/0`。所用测试入口创建临时业务数据，请勿指向生产库。

```powershell
uv run --locked python -m scripts.demo_release --out "$env:TEMP/youju-demo.json"
uv run --locked pytest tests/e2e/test_traceability_flow.py tests/e2e/test_incomplete_answer.py tests/e2e/test_document_lifecycle.py -q
```

2026-12-02 在 `d00994b` 上复测三幕退出 0：正常回答、未完成拒答、更新失败后旧版本仍可答；三个文件 19 项全过，全量 274 项收集、272 通过、1 跳过、1 未选中，代码覆盖率 93.04%（上一轮 2026-12-01 于 `5709a82` 为 272 项收集 / 270 通过 / 92.95%；2026-11-23 在 `9be8e1e` 上的定向 E2E 为 24 项，是合并重复用例前的记录）。数据库和 Redis 为真实服务，模型调用使用确定性替身，语料为合成文档。独立的 [冻结回归](../reports/verification/closeout-checks-v1.md) 以 `fb94e12` 为准。

## 面试讲解

有据 Youju 为 Agent 提供可回查的企业文档证据。稠密检索与中文 BM25 通过加权 RRF 融合，生成前判断证据相关性，生成后校验引用、数值、关系与完整度。回答可以回到原文与当次运行，文档更新失败时还能用旧索引答新问题。LocalLife 承担决策编排与多轮会话，通过 stdio MCP 查询知识并回查运行。
