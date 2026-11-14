# 测试与评测

## 1. 结构与分工

测试按**域**组织，文件名即边界，一个文件对应一类能力。

### `packages/rag/tests`（423 项，覆盖率 85%）

| 文件 | 项数 | 覆盖什么 |
|---|---|---|
| `test_reasoning.py` | 119 | 推理层：实体识别、比较、两跳、区间/排名比较 |
| `test_answer_verification.py` | 95 | 答案抽取、证据门控（时间 / 值型 / 产品实体）、事实级数字校验、判分口径 |
| `test_retrieval.py` | 50 | Dense + BM25 + RRF、重排、向量缓存、嵌入后端与降级 |
| `test_ingestion.py` | 44 | 切分、文档状态、索引构建、增量复用、知识库管理 |
| `test_infra.py` | 24 | 配置、数据模型、ID、SQLite 迁移、运行记录 |
| `test_workflow.py` | 23 | 图编排、反思重试、失败归因 |
| `test_serving.py` | 17 | HTTP API 与 MCP 工具契约 |
| `test_evaluation.py` | 10 | 评测器与指标 |
| `test_demo.py` | 7 | 演示数据一致性、seed 幂等、全用例回归、库外型号拒答 |
| `test_hardening.py` | 58 | 企业级治理专项：融合信号保留、配置密钥脱敏、上传三闸、错误码、TTLCache、迁移幂等、N+1、查询缓存与失效、API 鉴权 |
| `test_production.py` | 19 | 生产运行面：配置护栏矩阵、探针语义（live 不查依赖 / ready 查依赖）、Prometheus 文本格式与标签转义、指标端点 404/503 降级 |
| `test_advanced_retrieval.py` | 34 | 高级检索：精确/IVF 索引等价与召回、`.npz` 往返与损坏回退、父子分块区间对齐、查询重写规则、多路召回与 channels、父/子上下文回填、旧契约兼容 |
| `test_bm25_index.py` | 64 | 倒排索引与朴素参考实现的**分数/排序参数化等价性** |

### `packages/agent/tests`（149 项，覆盖率 72%）

| 文件 | 项数 | 覆盖什么 |
|---|---|---|
| `test_agent_core.py` | 75 | ReAct 循环、协议解析、工具分派、多轮、上下文压缩 |
| `test_serving.py` | 35 | MCP 桥接、指标、事件日志、OpenAI 兼容层、配置 |
| `test_usage.py` | 16 | token 计量与成本估算 |
| `test_evaluation.py` | 14 | 评测任务执行与报告 |
| `test_cli.py` | 15 | 知识库 CLI、嵌入参数解析、配置默认值一致性 |
| `test_budget.py` | 6 | 会话预算与锁（Redis 路径，用 FakeRedis） |
| `test_memory_budget.py` | 5 | 内存后端 |
| `test_sqlite_budget.py` | 5 | SQLite 后端（跨实例持久化） |
| `test_hardening.py` | 75 | 企业级治理专项：错误码矩阵与死分支、鉴权/令牌桶/体长限制、TTL 与 LRU 容量、文件缓存 mtime、SSE 兜底、配置一致性、trace_id |
| `test_evaluation_module.py` | 35 | 评测引擎：断言语义矩阵、套件校验与加载、单例超时/异常兜底、指标聚合与并发、报告存档往返、回归分类与门禁容差 |
| `test_production.py` | 22 | 生产运行面：环境护栏六类风险、演示数据门禁、探针 503、指标鉴权、`serve` 启动门禁 |
| `test_memory.py` | 27 | 长期记忆：分词与 NFKC、会话/任务/用户隔离、upsert-by-key、更新与 TTL 重计时、过期清理、打分排序、注入上限、SQLite 跨实例持久化、集成降级 |

被测代码是外部服务时一律用桩：`ScriptedLLM`（可预测的回复序列）、`FakeRedis`、
stub MCP 后端。**测试零网络依赖**，否则无法在 CI 上稳定跑。

### 企业级治理新增的专项测试

改造后新增的测试按「**能拦住什么回归**」归为三类，文件名以 `test_hardening.py` /
`test_bm25_index.py` 等为准（详见 [演进记录](history.md)）：

| 类型 | 覆盖内容 | 为什么必须有 |
|---|---|---|
| **等价性测试** | 倒排索引与原朴素实现的 BM25 分数逐值一致、`ranked_indices()` 顺序一致；`argpartition` TopK 与全量排序结果一致 | 性能优化最容易悄悄改变结果，必须证明「只改访问路径、不改语义」 |
| **契约测试** | 错误码 / HTTP 状态码矩阵（400/401/409/413/429/502/503/504/500）、响应体不含原始异常文本、密钥快照脱敏、SSE 最终答案兜底 | 对外契约一旦漂移，集成方静默出错 |
| **竞态与边界测试** | TTL 过期与 LRU 容量淘汰、异步取消后会话锁可重入、缓存 mtime 失效、上传大小/类型/控制字符、迁移幂等、鉴权与限流 | 这类缺陷在功能测试里全绿、只在长驻或异常路径暴露 |

> 一个教训写在这里：改造前 `tests/test_workflow.py` 用 stub 替换了 `fuse_round_results`，
> 而 `test_retrieval.py` 构造的命中对象本就不带融合字段，导致「RRF 信号被清零」这个
> **功能缺陷在 389 项全绿的情况下长期存在**。因此新增测试优先补组合链路，而不是继续堆单测。


### 代码减负体检（`make audit` / `ops.py audit`）

五个工具各答一个问题，全部只报告、不自动改：

| 工具 | 检查 | 门禁 |
|---|---|---|
| vulture | 死代码（未调用函数/变量/导入） | 置信度 ≥80 阻断 |
| pylint `duplicate-code` | 复制粘贴段落 | ≥8 行阻断 |
| deptry | 依赖声明与使用不一致 | 阻断 |
| import-linter | 跨包反向依赖 | 阻断 |
| radon | 圈复杂度 | 只打印 E 级（≥31），不阻断 |

误报策略与选型理由见 [演进记录 §6.3](history.md)。

## 1.1 质量门禁

```powershell
uv run ruff check . ; uv run ruff format --check .     # 静态检查
uv run mypy packages/agent/src packages/rag/src        # 类型检查
uv run pre-commit run --all-files                      # 提交前全量门禁
```

CI（`.github/workflows/ci.yml`）依次执行 lint → format → 两套测试（带覆盖率门槛）→
类型检查 → 密钥扫描，任一红灯阻断合并。本地钩子统一走 `uv run`，与 CI 共用
同一个 `uv.lock` 和虚拟环境，避免「本地过、CI 挂」。

> 两套测试仍要**分目录跑**：`demo`、`evaluation` 是包内目录且两边有同名测试文件，
> 从仓库根一次跑两个目录会因模块解析方式报错。

## 2. 端到端评测

`react-agent eval` 跑 `packages/rag/demo/cases.json` 的全部用例（当前 **20 条**）：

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

当前 **20/20**（可答 16/16、拒答 4/4），确定性嵌入离线跑通。

> **评测前先停掉 `serve`**：两者共用同一个 SQLite 库（单写者），同时跑会抢写锁，
> 每次写入等 30 秒，表现像「卡住」。

用例分布：财务报告 14、合同条款 18、季度经营数据 10、产品线 6，覆盖取值、并列多诉求、
跨片段比较、两跳（含多属性）、区间比较（含实体别名与百分点口径）、排名区间、
库外拒答与复合极值拒答。

## 3. 判分口径

判据在 `evidence_reflective_rag.scoring`，评测与 demo 回归**共用同一套**：

```python
rows_of(answer)  # [(事实, 该行引用列表), ...]
citations_complete(answer)  # 每行至少一个引用
answer_matches(actual, expected)  # 事实多重集相等 + 每行有引用
```

按「事实集合」而不是「整串相等」比较的原因：多句合成按要素顺序输出、引用编号随检索排序变化，
整串比较会因排序差异假失败；而按集合比较仍能抓住真实回归（少一句、错一个数字都会失败）。

**多引用行是合法的**：比较明细行覆盖多个来源，
`len(citations) == len(facts)` 会误杀它（见 [answer-contract](design/answer-contract.md)）。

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
4. 用例改了文档也要改：`test_demo.py` 是「文档与用例的一致性检查」，两侧脱节会直接失败。

## 5. 覆盖率与基线

```powershell
# RAG：423 项，覆盖率 85%（CI 门槛 82%）
uv run pytest packages/rag/tests -q --cov=packages/rag/src/evidence_reflective_rag --cov-report=term

# Agent：149 项，覆盖率 72%（CI 门槛 68%）
cd packages/agent
uv run pytest tests -q --cov=src/text_react_agent --cov-report=term-missing
```

基线数字的取数方式：测试数取自 `pytest --collect-only -q` 的最后一行；覆盖率取自
`--cov-report=term` 的 `TOTAL` 行。

> **必须分目录跑**：`packages/rag` 与 `packages/agent` 各有 `demo/`、`evaluation/` 与同名测试文件
> （`test_serving.py`、`test_evaluation.py`）。从仓库根一次跑两个目录会报 4 个
> `ModuleNotFoundError: No module named 'demo' / 'evaluation'`——这是 pytest 的模块解析方式导致的，
> 不是代码问题。CI 同样是分两步跑。**改动代码后同步更新** `docs/overview.md`、
> `README.md` 与本节三处的数字。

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

默认跳过 1 条，它需要真正拉起知识库引擎子进程：

```powershell
cd packages/agent
$env:RAG_INTEGRATION='1'; uv run pytest tests -k real_mcp
```

它要求 `RAG_MCP_*` 指向可用的引擎项目与数据目录，并读取两端共享的 `demo/cases.json`；
缺文件时 `skip` 而不是失败，避免在无环境时误报。
