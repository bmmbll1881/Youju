# 知识库引擎

可溯源知识库问答的知识库侧：纯文本 / PDF / Word / HTML 统一建索引 → 混合检索 → 证据门控 → 反思重检索 →
（确定性推理层 / 抽取式生成）→ 三道校验 → 失败归因。

本文件只写**本包的边界与单独运行方式**。安装、配置、调用与架构说明见：
[仓库根 README](../../README.md)、[需求](../../docs/overview.md)、
[系统设计](../../docs/design/architecture.md)、[使用说明](../../docs/usage.md)、
[测试与评测](../../docs/testing.md)。

## 目录

```text
packages/rag/
├── src/evidence_reflective_rag/
│   ├── graph.py                 # LangGraph 流水线：initialize → retrieve → gate → generation → verification → finalize
│   ├── retrieval.py  bm25.py  rerank.py        # 混合检索与重排
│   ├── evidence.py             # 证据门控（时间约束 / 值型检查 / 分差门槛 / 比较类豁免）
│   ├── answer.py               # 抽取式生成（按要素取最少整句）
│   ├── comparison.py           # 跨片段比较（极值 + 候选明细）
│   ├── multihop.py             # 两跳（比较定实体 → 取该实体其他属性）
│   ├── delta.py                # 区间比较（差值 + 百分比）与排名比较
│   ├── entities.py             # 实体识别（季度/年份/机构/产品）
│   ├── factcheck.py  verifier.py  scoring.py   # 事实级校验 / 三道校验 / 判分口径
│   ├── failure_attribution.py  # 失败归因（failure_type + detail）
│   ├── mcp_server.py  api.py   # MCP 工具与 HTTP API
│   ├── errors.py  observability.py   # 领域异常 / 稳定错误码、结构化日志与节点耗时
│   ├── cache.py  security.py  thresholds.py  # TTL LRU、上传三闸、阈值单一事实来源
│   ├── vector_store.py         # 向量索引（精确 / IVF）+ .npz 存取（候选生成后端）
│   ├── query_rewrite.py        # 查询重写（归一化/去疑问词/同义/季度/并列拆分）
│   └── config.py ingestion.py repositories.py db.py …
├── demo/                       # 演示语料 + cases.json（两端共用测试数据）+ seed/run
├── evaluation/                 # 评测器与数据集
└── tests/                      # 12 个按域组织的测试文件（含治理专项、BM25 等价性、高级检索）
```

## 单独运行

依赖由仓库根的 uv workspace 统一管理，在仓库根执行一次 `uv sync` 即可。

```powershell
cd packages/rag

# 临时数据目录跑全套演示用例（结束即清理）
uv run python -m demo.run_demo

# 保留数据：先建库再跑
uv run python -m demo.seed_demo --data-dir demo/data
uv run python -m demo.run_demo --data-dir demo/data

# 测试（564 项，覆盖率 91%）
uv run pytest -q
uv run pytest -q --cov=src/evidence_reflective_rag --cov-report=term
```

`seed_demo` 是幂等的：已建好的库复用，缺哪个库补哪个（不需要删数据目录重建）；
`--rebuild` 只重建索引，不删文档与记录。

## HTTP API

这是**独立调试入口**：单独运行引擎、查 Run / Trace 时使用。产品主链路不启动这个 app，
问答服务的 HTTP 入口在 `packages/agent`；跨组件的链路划分见
[系统设计 §1.1、§11](../../docs/design/architecture.md#11-可选与调试入口不属主链路)。

```powershell
$env:RAG_DATA_DIR = (Resolve-Path "demo/data").Path
uv run python -m uvicorn evidence_reflective_rag.main:app --host 127.0.0.1 --port 8080
```

| 端点 | 用途 |
|---|---|
| `GET /health` | 健康与就绪状态 |
| `POST /v1/query` | 问答 |
| `GET /v1/runs/{run_id}` | 运行详情与 trace |
| `GET /v1/runs/{run_id}/failure-report` | 失败报告（含 `detail`） |

## 作为 MCP Server

```powershell
$env:RAG_DATA_DIR = (Resolve-Path "demo/data").Path
$env:RAG_KB_ALIASES = "financial_report=财务报告,contract=合同条款,quarterly=季度经营数据,products=产品线数据"
$env:RAG_DEFAULT_KB = "financial_report"
uv run python -m evidence_reflective_rag.mcp_server
```

stdout 只承载 MCP 协议消息，日志与诊断走 stderr；启动时先校验配置并预热容器，
配置错误在握手阶段就暴露。

| 工具 | 用途 |
|---|---|
| `knowledge_search` | 面向 Agent 的主工具：按别名/名称/ID 作答 |
| `rag_health` | 数据目录与各知识库就绪状态 |
| `rag_retrieve` | 只检索不生成，用于调试与评测 |
| `rag_query` | 低级问答，需显式 `knowledge_base_id` |
| `rag_run_detail` | 完整 Run、trace 与失败报告 |

返回契约、状态枚举与 `reason` 字段见
[系统设计 §8.1](../../docs/design/architecture.md)。

## 评测

```powershell
# 从仓库根：跑两端共用的 48 条用例（路由 / 答案 / 引用 / 原因）
uv run react-agent eval

# 本包的 RAGAS / 自定义指标评测
cd packages/rag
uv run python -m evaluation.run_eval --dataset evaluation/datasets/rag_eval.jsonl `
  --output evaluation/results/baseline.json --base-url http://127.0.0.1:8080 --data-dir demo/data
```

RAGAS 需要额外模型配置，默认关闭；本地自定义指标不需要 RAGAS / Ollama / 远程 LLM。
