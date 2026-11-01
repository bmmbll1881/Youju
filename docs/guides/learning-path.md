# 学习路径（面向面试）

目标：**能从一次 HTTP 请求讲到一条 `[S1]` 引用怎么产生**，并能在关键位置改代码、说清代价。
按依赖顺序编排，前一阶段是后一阶段的前提；每阶段给出可执行的验证动作与预期产出。

总投入约 **7–9 天**（每天 3–4 小时），碎片时间约两周。

## 依赖关系

```text
S0 跑起来与地图        （先能在本机问出四类问题，否则后面全是纸上谈兵）
 └─> S1 契约与端到端链路 （一次问答怎么穿过去：Agent → MCP → RAG → 回传）
      ├─> S2 RAG 流水线与门控      （决定"答不答"）
      │    └─> S3 生成与三道校验    （决定"答什么、能不能过"）
      │         └─> S4 推理层四件套  （比较 / 两跳 / 区间 / 实体，面试主战场）
      ├─> S5 Agent 侧工程          （循环、预算、并发、长上下文）
      └─> S6 数据、评测与回归       （改完怎么证明没坏）
                     └─> S7 面试叙事与自测
```

S2/S3/S4 是**纵向依赖**（必须按序，后者用前者的产物）；S5、S6 与主干**横向并行**，
可以穿插。不要把 S4 提前到 S2 之前——推理层读的是 `EvidenceSet`，不理解证据结构会读成天书。

## S0 跑起来与地图（0.5 天）

**目标**：本机能跑，能说出四条执行路径分别落在哪些模块。

**背景知识**：Python 3.11、uv workspace 概念、Ollama 与嵌入的基本概念（向量空间、维度）。

**必读**（由浅入深，别跳）：

| 顺序 | 文件 | 读什么 |
|---|---|---|
| 1 | `README.md` | 定位、四条执行路径、目录树、质量基线 |
| 2 | `docs/requirements.md` | 功能需求表（F1–F18）与非目标 |
| 3 | `docs/design/architecture.md` §1–§3 | 分层图、流水线节点、生成优先级 |
| 4 | `docs/guides/usage.md` §2–§3 | 安装、启动、调用 |

**动手验证**

```powershell
uv sync
uv run react-agent doctor --full
uv run react-agent serve
```

分别问四类问题（每条都要看到 `[Sx]`）：取值型、比较型、链式、算术型，
外加一条库外问题（应拒答并给 `reason`）。

**预期产出**：一张自己画的调用链草图（手写即可），标出
`HTTP → agent → MCP → rag graph → 校验 → 返回` 的五个环节。

---

## S1 契约与端到端链路（1 天）

**目标**：说清一次问答穿过哪些进程、契约长什么样、非 `success` 时发生了什么。

**背景知识**：MCP（stdio transport）、JSON-RPC、FastAPI 生命周期、SSE、`contextvar`。

**必读**：

| 顺序 | 文件 | 关键符号 |
|---|---|---|
| 1 | `docs/design/architecture.md` §8 | 契约字段、状态枚举、`reason` 的来历 |
| 2 | `packages/rag/src/evidence_reflective_rag/mcp_server.py`（387 行） | `knowledge_search`、`_shape_result`、`main` |
| 3 | `packages/agent/knowledge_backend.py`（186 行） | `KnowledgeBackend` 协议、`Mcp` / `Stub` / `Null` 三种实现 |
| 4 | `packages/agent/tool_dispatch.py`（204 行） | `execute_tool_async`、`constraint_for`、`format_observation` |
| 5 | `packages/agent/agent.py` | `run_agent` 主循环、`HistoryManager`、`call_llm` |
| 6 | `packages/agent/mcp_client.py`（252 行） | 子进程拉起、会话复用、超时 |

**为什么这样排**：先看契约（对外承诺），再看两端如何各自实现它；`mcp_client` 放最后，
因为它只是传输层，先读容易被会话复用的细节带偏。

**动手验证**（任选两个）

1. 在 `_shape_result` 里加一个字段（如 `answer_lines`），重启服务，观察 Agent 的
   `knowledge_result` 事件与 `format_observation` 输出里是否出现；
2. 把某条问句强制返回 `abstain`，确认历史里出现代码注入的 `[系统约束]`，且模型没编答案。

**预期产出**：一张端到端时序图 + 一张契约字段表（字段 / 谁产生 / 谁消费 / 为空时的含义）。

---

## S2 RAG 流水线与证据门控（1–1.5 天）

**目标**：说清"答不答"由谁决定、阈值为什么按后端自适应、比较类为什么豁免。

**背景知识**：LangGraph 的 `StateGraph` 与条件边、余弦相似度与归一化（可为负）、
BM25 与 RRF 融合、CJK bigram 切词。

**必读**：

| 顺序 | 文件 | 关键符号 |
|---|---|---|
| 1 | `packages/rag/src/evidence_reflective_rag/graph.py`（445 行） | `RagGraphState`、`build_rag_graph`、`gate_route`、`generation_route`、`verification_route` |
| 2 | `schemas.py`（273 行） | `RetrievalHit`、`EvidenceSet`、`EvidenceDecision`、`Run`、`FailureReport` |
| 3 | `evidence.py`（198 行） | `EvidenceGate.evaluate`：时间约束、值型检查、分差门槛、比较类豁免 |
| 4 | `retrieval.py`（486 行，选读） | `DenseRetriever`、RRF 融合、向量缓存 `_VectorSnapshot` |
| 5 | `bm25.py`、`rerank.py` | 关键词一路与重排 |
| 6 | `container.py` | 阈值自适应 `_DEFAULT_MIN_SCORE` / `_DEFAULT_MIN_MARGIN`、组件装配 |

**注意**：`repositories.py`（574 行）**不要现在读**，它是最长文件但只是持久化；
等到需要讲"trace 怎么存"时再翻。

**动手验证**

1. 把 `RAG_EVIDENCE_MIN_SCORE` 调到很高，重跑取值型问题：应当拒答，且 `reason` 报分数不足；
2. 关掉 `RAG_ENABLE_HYBRID_SEARCH` 对比同一问题的检索结果；
3. 给 `EvidenceGate` 写一条单测：负余弦 + 比较类问句 → `ANSWER`（照 `test_answer_verification.py` 的写法）。

**预期产出**：状态机图（含三条条件边的条件）+ 一段能讲 2 分钟的"阈值为什么按索引记录的后端取"。

---

## S3 生成与三道校验（1–1.5 天）

**目标**：说清答案怎么被"挑"出来、三道校验各拦什么、判分口径为什么按行。

**背景知识**：句子级抽取 vs 生成式、bigram 覆盖率、属性-数值绑定、
中文数字归一化、多集（multiset）比较。

**必读**：

| 顺序 | 文件 | 关键符号 |
|---|---|---|
| 1 | `docs/design/answer-contract.md` | R1–R8、三类行、禁用写法 |
| 2 | `answer.py`（271 行） | `AnswerSelector`、`SplitSentences`、`_is_near_duplicate` |
| 3 | `verifier.py`（433 行） | `AnswerParser`、`CitationFormatVerifier`、`ClaimCitationVerifier`、`NumericConsistencyVerifier`、`DeltaClaimVerifier` |
| 4 | `factcheck.py`（367 行） | `extract_facts`、`check_claim`、中文数字与单位归一 |
| 5 | `scoring.py`（短） | `rows_of`、`citations_complete`、`answer_matches` |
| 6 | `evidence_reflective_rag/graph.py` 的 `verification` 与 `verification_route` | 派生行分流 |

**动手验证**

1. 手工构造"数字都对但属性配错"的答案（把毛利率写成研发费用的值），跑校验，确认 `verification_failed`；
2. 把 `scoring.answer_matches` 临时改成整串比较，跑 `react-agent eval`，观察哪些用例假失败——这能一次讲清"为什么按事实集合判"；
3. 给 `factcheck` 加一条中文数字用例（如"一百二十万元"）。

**预期产出**：一道题的三道防线图 + 一份 3 条反例清单（引用缺、属性错、派生算错），
每条注明是哪一层拦下的。

---

## S4 推理层四件套（2 天，面试主战场）

**目标**：说清"为什么取数与算术不交给模型"，并能给某个执行器加一种新问法而不破坏回归。

**背景知识**：极值与单位分组、百分点 vs 百分比、负基期/零基期、实体归一与粒度匹配、
"派生数值只能重算"的校验思路。

**必读**（按执行顺序，先实体后三个执行器）：

| 顺序 | 文件 | 关键符号 |
|---|---|---|
| 1 | `entities.py`（326 行） | `Entity`、`extract`、`canonical`、`same_product`、`matches`、`label_for` |
| 2 | `comparison.py`（304 行） | `detect`、`compare_with_direction`、`_render`（结论 + 明细）、`parse_value` |
| 3 | `multihop.py`（329 行） | `detect`、`ambiguous`、`resolve`、`_primary_entity`、`_pool`、`_time_conflict` |
| 4 | `delta.py`（520 行） | `detect`、`compute`、`_outcome`（算术唯一出口）、`detect_rank`、`compute_ranked`、`verify_line` |
| 5 | `graph.py` 的 `generation`（185–335 行） | 四级优先级：区间 → 两跳 → 歧义 → 比较 → 抽取 |
| 6 | `docs/design/decisions.md` D12–D13 | 为什么删掉比较类分数门槛、为什么复合问句不给模型 |

**读法提示**：`delta.py` 最长（520 行），但真正的算术只在 `_outcome` 一个函数里；
其他都是识别、取数、渲染。先读 `_outcome` 和 `verify_line`，再回头看 `detect` 的正则。

**动手验证**（选一个，做完整）

1. **扩展**：给 `entities.py` 加一类实体（例如"月份"），让比较与两跳都能用；
   要求 `react-agent eval` 仍为 48/48；
2. **改行为**：改 `comparison._render` 的明细行格式（例如加上名次），同步改 `cases.json`
   的期望答案，验证判分仍按事实集合通过；
3. **反例**：构造"三期趋势"问句（第一到第四季度连续增长吗），确认它拒答并说明原因，
   然后写下要支持它需要新增什么（连续差分执行器 + 序列化输出）。

**预期产出**：一张矩阵——**问句形态 → 执行器 → 输出行数 → 校验方式 → 不足时的拒答理由**，
以及一段"为什么复合问句不交给模型"的 90 秒陈述。

---

## S5 Agent 侧工程（1 天，可与 S3 并行）

**目标**：说清 ReAct 循环怎么防失控、并发与预算怎么隔离、长会话怎么不丢引用。

**背景知识**：ReAct 范式、SSE 事件流、`contextvar` 归属、Redis/SQLite 锁与 TTL、
上下文压缩策略。

**必读**：

| 顺序 | 文件 | 关键符号 |
|---|---|---|
| 1 | `agent.py`（638 行） | `run_agent`、`HistoryManager`、`call_llm`、`_retry`、步骤预算 |
| 2 | `parser.py`、`prompts.py` | 工具清单由注册表生成（消除提示词漂移） |
| 3 | `tools.py`（189 行） | `safe_path` 白名单、注册表、`execute_tool` |
| 4 | `budget.py`（350 行） | 三种后端的同一套契约、锁 |
| 5 | `context.py`（179 行） | 摘要结构、保留窗口对齐、节流 |
| 6 | `api.py`、`openai_compat.py`、`metrics.py`、`usage.py` | 接口与观测 |

**动手验证**

1. 加一个只读工具（如 `list_files`），走注册表 → 提示词自动出现 → 模型能调用；
2. `SESSION_BACKEND=sqlite` 下重启服务，确认上一进程的对话能读回；
3. 触发一次长会话压缩，检查摘要里是否保留 `[S1]` 与数字；
4. 打开 `/metrics`，确认 `knowledge.by_status` 与 `by_reason` 有计数。

**预期产出**：一轮 ReAct 的事件序列图（`step_start → tool_call → tool_output → knowledge_result → final_answer`），
并标注每类事件里哪些字段是"给机器看"、哪些是"给人看"。

---

## S6 数据、评测与回归（1 天）

**目标**：改完代码能自己证明没坏；能说清用例从哪来到哪去。

**背景知识**：SQLite 事务与迁移、内容哈希去重、增量索引、CI 与覆盖率口径。

**必读**：

| 顺序 | 文件 | 关键符号 |
|---|---|---|
| 1 | `docs/guides/testing.md` | 17 个测试文件的分工、判分口径、加用例流程 |
| 2 | `packages/rag/demo/cases.json` | 48 条用例的字段含义（`min_top_k`、`expected_failure_reason`） |
| 3 | `demo/seed_demo.py`、`demo/run_demo.py` | 幂等建库、增量补齐 |
| 4 | `ingestion.py`、`chunking.py` | 切分边界、增量复用 |
| 5 | `db.py`、`repositories.py`（现在读） | 表结构、`_apply_migrations` 轻量补列、trace 落库 |
| 6 | `packages/agent/react_agent_cli.py` 的 `eval` | 四项指标的取数方式 |

**动手验证**

1. 加一条用例并**故意写错**期望答案，看评测如何报错（理解四项指标各自的失败信息）；
2. 改一份演示文档，跑 `seed_demo`（不删库），确认增量建库与索引复用；
3. 跑一遍 CI 等价命令：`ruff check` + `ruff format --check` + 两套 pytest + 覆盖率。

**预期产出**：一份"改动类型 → 影响面 → 验证命令"清单（例如改 `comparison` 要跑
`test_reasoning.py` + `eval --filter quarterly`）。

---

## S7 面试叙事与自测（0.5–1 天）

**目标**：3 分钟讲清项目，5 个深挖问题不慌。

**必读**：`docs/design/decisions.md` 全部（18 条，每条都有"代价"一栏，这是被追问时的弹药）。

**准备三段陈述**

1. **问题与边界**（60 秒）：为什么通用 RAG 不可用 → 两个第一约束（可溯源、可拒答）→
   明确不做什么（多租户、分布式、自由生成）；
2. **一个技术亮点讲透**（90 秒）：选"派生数值只能重算"——原文里没有差值，任何字面校验都失效，
   所以生成端显式标记派生行、校验端从引用片段重算；
3. **一个真实 bug 的排查过程**（60 秒）：负数没被解析（`-30万元` 读成 30 万）→
   加 `(?<![\d.])-?` 并防止 `3-5万` 被读成 -5万 → 补回归用例。

**自测清单**（能答上来再上桌）

- [ ] 为什么比较类的答案要两行？只给一行会怎样？
- [ ] 为什么两跳只检索一次，代价是什么？
- [ ] 负基期为什么不给百分比？零基期呢？
- [ ] 归一化余弦为负时，门控为什么不能设 0 阈值？
- [ ] `FAILURE_TYPE` 和 `detail` 为什么要分开？
- [ ] 明细行为什么不参与字面校验，靠什么保证没编造？
- [ ] 为什么测试"看起来重复"却没删？（AST 断言签名 + 独享覆盖行两项取证）

**预期产出**：三段陈述的逐字稿 + 自测清单全部打勾。

## 时间分配建议

| 阶段 | 时间 | 是否可跳过 |
|---|---|---|
| S0 | 0.5 天 | 不可 |
| S1 | 1 天 | 不可 |
| S2 | 1–1.5 天 | 不可 |
| S3 | 1–1.5 天 | 不可 |
| S4 | 2 天 | 不可（面试主战场） |
| S5 | 1 天 | 可压缩到半天（只读 `agent.py` + `context.py`） |
| S6 | 1 天 | 可压缩到半天（只跑评测与 CI） |
| S7 | 0.5–1 天 | 不可 |

**常见的错误学法**（都会浪费时间）：

1. 从 `repositories.py`（574 行）开始——最长但不承载任何判断逻辑；
2. 先读测试——17 个文件的断言密度很高，没有主链概念会看散；
3. 跳过 S0 直接读代码——四条执行路径分不清时，`generation` 的优先级顺序毫无意义；
4. 只读不跑——本项目的关键结论（阈值、退化、拒答原因）全是实测出来的，不跑等于背书。
