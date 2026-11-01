# 测试与评测

## 1. 结构与分工

测试按**域**组织，文件名即边界；一个文件对应一类能力，不再按函数拆碎。

### `packages/rag/tests`（377 项，覆盖率 91%）

| 文件 | 项数 | 覆盖什么 |
|---|---|---|
| `test_reasoning.py` | 119 | 推理层：实体识别、比较、两跳、区间/排名比较 |
| `test_answer_verification.py` | 92 | 答案抽取、证据门控、事实级数字校验、判分口径 |
| `test_retrieval.py` | 50 | Dense + BM25 + RRF、重排、向量缓存、嵌入后端与降级 |
| `test_ingestion.py` | 36 | 切分、文档状态、索引构建、增量复用、知识库管理 |
| `test_infra.py` | 24 | 配置、数据模型、ID、SQLite 迁移、运行记录 |
| `test_workflow.py` | 23 | 图编排、反思重试、失败归因 |
| `test_serving.py` | 17 | HTTP API 与 MCP 工具契约 |
| `test_evaluation.py` | 10 | 评测器与指标 |
| `test_demo.py` | 6 | 演示数据一致性、seed 幂等、全用例回归 |

### `packages/agent/tests`（167 项，166 通过 + 1 跳过，核心模块 83%）

| 文件 | 项数 | 覆盖什么 |
|---|---|---|
| `test_agent_core.py` | 73 | ReAct 循环、协议解析、工具分派、多轮、上下文压缩 |
| `test_serving.py` | 35 | MCP 桥接、指标、事件日志、OpenAI 兼容层、配置 |
| `test_usage.py` | 16 | token 计量与成本估算 |
| `test_evaluation.py` | 14 | 评测任务执行与报告 |
| `test_cli.py` | 13 | 知识库 CLI 与嵌入参数解析 |
| `test_budget.py` | 6 | 会话预算与锁（Redis 路径，用 FakeRedis） |
| `test_memory_budget.py` | 5 | 内存后端 |
| `test_sqlite_budget.py` | 5 | SQLite 后端（跨实例持久化） |

被测代码是外部服务时一律用桩：`ScriptedLLM`（可预测的回复序列）、`FakeRedis`、
stub MCP 后端。**测试零网络依赖**，否则无法在 CI 上稳定跑。

## 2. 端到端评测

`react-agent eval` 跑 `packages/rag/demo/cases.json` 的全部用例（当前 **48 条**）：

```powershell
uv run react-agent eval                      # 全部
uv run react-agent eval --filter finance --verbose
uv run react-agent eval --json               # 机器可读，便于 CI 比对
```

| 指标 | 判定 |
|---|---|
| 路由 | `run.route` 与用例 `expected_route` 一致 |
| 答案 | 事实多重集相等（行序与引用编号允许变化） |
| 引用 | 每行事实至少一个引用（`scoring.citations_complete`） |
| 原因 | 拒答用例的失败报告 `detail` 包含 `expected_failure_reason`；成功用例要求无失败报告 |

当前 **48/48**（可答 41/41、拒答 5/5，另 2 条排名区间），语义嵌入与确定性嵌入各跑一遍。

> **评测前先停掉 `serve`**：两者共用同一个 SQLite 库（单写者），同时跑会抢写锁，
> 每次写入等 30 秒，表现像"卡住"。

用例分布：财务报告 14、合同条款 18、季度经营数据 10、产品线 6，覆盖取值、并列多诉求、
跨片段比较、两跳（含多属性）、区间比较（含实体别名与百分点口径）、排名区间、
库外拒答与复合极值拒答。

## 3. 判分口径

判据在 `evidence_reflective_rag.scoring`，评测与 demo 回归**共用同一套**：

```python
rows_of(answer)            # [(事实, 该行引用列表), ...]
citations_complete(answer) # 每行至少一个引用
answer_matches(actual, expected)  # 事实多重集相等 + 每行有引用
```

按"事实集合"而不是"整串相等"比较的原因：多句合成按要素顺序输出、引用编号随检索排序变化，
整串比较会因排序差异假失败；而按集合比较仍能抓住真实回归（少一句、错一个数字都会失败）。

**多引用行是合法的**：比较明细行覆盖多个来源，`len(citations) == len(facts)` 会误杀它
（见 [answer-contract](../design/answer-contract.md#7-v1--v2-变更)）。

## 4. 加一条用例

1. 在 `packages/rag/demo/cases.json` 里加一条：

```json
{
  "id": "quarterly_rank_delta",
  "knowledge_base": "quarterly",
  "question": "毛利率最高的季度比第二名高多少？",
  "expected_route": "success",
  "expected_answer": "2025年第三季度毛利率为35%。 [S1]\n2025年第二季度毛利率为32%。 [S1]\n第三季度毛利率较第二季度增长3个百分点，相对增幅9.38%。 [S1]",
  "expected_citations": ["S1"],
  "expected_failure_reason": null,
  "min_top_k": 4,
  "agent_task": "根据文档回答：…",
  "note": "这条用例想验证什么"
}
```

2. 拒答用例给 `expected_failure_reason`（原因片段，例如 `"2027年第一季度"`）。
   只在原因**跨后端稳定**时才声明——某条问句在确定性嵌入下先被分数门槛拦、在语义嵌入下才走到
   歧义检查，原因随后端变化，断言它只会制造假失败。
3. 跑 `uv run react-agent eval --filter <id> --verbose`，再跑 `pytest packages/rag/tests/test_demo.py`。
   `test_demo.py` 会校验 `expected_answer` 的每条事实都能在源文档里溯源（明细行按数值逐个核对）。
4. 用例改了文档也要改：`test_demo.py` 是"文档与用例的一致性检查"，两侧脱节会直接失败。

## 5. 覆盖率与基线

```powershell
# RAG：377 项，覆盖率 91%
uv run pytest packages/rag/tests -q --cov=packages/rag/src/evidence_reflective_rag --cov-report=term

# Agent：166 通过 / 1 跳过，核心模块 83%
cd packages/agent
uv run pytest tests -q --cov=. --cov-report=term-missing
```

基线数字的取数方式：测试数取自 `pytest --collect-only -q` 的最后一行；覆盖率取自
`--cov-report=term` 的 `TOTAL` 行。

> **必须分目录跑**：`packages/rag` 与 `packages/agent` 各有 `demo/`、`evaluation/` 与同名测试文件
> （`test_serving.py`、`test_evaluation.py`）。从仓库根一次跑两个目录会报 4 个
> `ModuleNotFoundError: No module named 'demo' / 'evaluation'`——这是 pytest 的模块解析方式导致的，
> 不是代码问题。CI 同样是分两步跑。**改动代码后同步更新** `docs/requirements.md`、
`README.md` 与本节三处的数字——它们曾经各写一份、彼此矛盾。

覆盖率洼地（已知，暂不补）：`reflection.py`、`mcp_client.py`、`openai_compat.py`。
前两者依赖真实 LLM / 子进程，后者主要是 SSE 编排，已补契约形状测试。

## 6. 静态检查与 CI

```powershell
uv run ruff check .            # 零告警
uv run ruff format --check .
```

`.github/workflows/ci.yml` 在 push / PR 上跑：`ruff check` + `ruff format --check` +
两套 pytest + RAG 覆盖率报告。CI 不启动 Ollama，因此**只跑确定性路径**；
语义嵌入相关的验证在本地做（这也是评测要两种嵌入各跑一遍的原因）。

## 7. 真实 MCP 子进程集成测试

默认跳过 1 条，它需要真正拉起 RAG 子进程：

```powershell
cd packages/agent
$env:RAG_INTEGRATION='1'; uv run pytest tests -k real_mcp
```

它要求 `RAG_MCP_*` 指向可用的 RAG 项目与数据目录，并读取两端共享的 `demo/cases.json`；
缺文件时 `skip` 而不是失败，避免在无环境时误报。

## 8. 为什么"看起来重复"的用例没删

整理测试结构时做过两项取证，结论是**大部分相似用例不是冗余**：

| 取证手段 | 发现 | 处置 |
|---|---|---|
| AST 比对全部测试的断言签名 | 9 组签名相同，逐组确认输入不同、走的是不同分支（值型检查 / 分差门槛 / 多要素豁免） | 保留 |
| `--cov-context=test` 统计独享覆盖行 | 330 个测试没有独享行——那是参数化用例的常态 | 保留 |
| 手工审查 | 48 条"答案可溯源"参数化 = 数据一致性检查 | 合并为 1 次遍历（失败信息已带 case id） |
| 手工审查 | 1 条对称的实体匹配用例（比对实现本就对称） | 删除 |

净效果：文件数 35 + 19 → 9 + 8，覆盖率不变（91% / 83%）。
