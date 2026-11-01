# 更新记录（CHANGELOG）

本文件是本仓库的**开发进度记录**：每完成一个可独立交付的阶段就追加一节，
写清楚「完成了什么 / 涉及哪些文件 / 遗留什么」，并给出对应的提交号。

阶段划分原则：一个提交 = 一个可独立交付、可回滚的阶段。
代码细节看 `git log`，本文只回答「现在能做什么、还差什么」。

---

## 进行中：v0.5 — 整体实现审计与收口

### 审计发现（2026-11-01）

对全仓 148 个跟踪文件、约 20k 行代码做了结构与行为扫描（ruff / 全量测试 /
配置项使用率 / 公共符号引用 / 端到端实测），识别出下列问题并按优先级排期。

| # | 优先级 | 问题 | 证据 | 状态 |
|---|---|---|---|---|
| 1 | P0 | **失败原因没有贯通**：门控/两跳/区间比较写出的具体原因（`EvidenceDecision.reason`，如「no evidence for 研发费用 on 第三季度」）在 `FailureAttributor` 里被压成按类型写死的静态 `root_cause`，MCP 与 Agent 侧只看到笼统的「证据不足」 | `failure_attribution.py` 的 `_ROOT_CAUSE_BY_TYPE`；`mcp_server._shape_result` | 待修 |
| 2 | P1 | **拒答原因无法回归**：`cases.json` 没有「期望的具体失败原因」字段，拒答用例只断言 `failure_type`，原因写错也测不出来 | `demo/cases.py`、`test_demo.py` | 待修 |
| 3 | P1 | **死配置**：`Settings.enable_memory` 无任何消费方（旧项目遗留），只被一条测试断言存在 | `config.py:98` | 已修（阶段三） |
| 4 | P1 | **文档与现状矛盾**：README 的「已知边界（P2 待办）」仍写着「usage 的 token 目前恒为 0」「真实语义嵌入未默认启用」「抽取式生成器对每个命中片段各抽一句话」——这三条分别已在 A16 / A12 / A14 修掉 | `README.md` 「已知边界」段 | 待修 |
| 5 | P2 | **可观测性缺口**：`/metrics` 只统计 Agent 自身 HTTP 路由，RAG 侧的路由分布（success/abstain/verification_failed）与拒答原因没有指标 | `agent/metrics.py` | 已修（阶段四） |
| 6 | P2 | **序列问句无执行器**：「第一季度到第四季度是连续增长吗」这类趋势问句目前明确拒答 | `delta.py` 只支持两点比较 | 已知边界 |

### 阶段进度

- [x] 阶段一：建立进度记录文件（本文），把审计结论固化成可追踪的表 —— 提交 `d77fb14`
- [x] 阶段二：失败原因贯通（#1）—— 见下节
- [x] 阶段三：回归护栏与清理（#2 #3）—— 见下节
- [x] 阶段四：可观测性补齐（#5）+ 收口验证 —— 见下节

> 审计结论：6 项里 5 项已修（#1 #2 #3 #4 #5），#6（序列/趋势问句无执行器）作为下一轮候选，
> 已在"遗留"里写明取舍理由。

### 阶段四：可观测性补齐（#5）与收口

**#5 `/metrics` 看不到知识库侧的结果**：之前只统计 Agent 自身的 HTTP 路由，
"答了还是拒了""为什么拒"完全不可见——HTTP 200 只说明服务活着。
现在 Agent 在处理 `knowledge_result` 时把 `status` / `failure_type` / `reason`
记进指标，`/metrics` 增加 `knowledge` 段：

```json
"knowledge": {
  "queries": 12,
  "by_status": {"success": 9, "abstain": 3},
  "by_failure_type": {"insufficient_coverage": 3},
  "by_reason": {"requested time constraints are missing from the retrieved evidence: #, Q#": 2}
}
```

原因里的数字被归一成 `#`（`_reason_bucket`），否则基数会随语料无限增长。
RAG 服务在另一个进程里，它的 trace 这里看不到——Agent 手里的这三个字段
是最省事、也足够用的观测口径。

**涉及文件**：`agent/metrics.py`（新增 `note_knowledge` 与 `knowledge` 段）、
`agent/agent.py`（知识库结果入指标）、`README.md`（`/metrics` 说明）。

**收口验证**：`packages/rag` 424 passed、`packages/agent` 162 passed / 1 skipped、
`react-agent eval` 48/48（路由 / 答案 / 引用 / 原因 四项全对）、ruff check + format 全过、
端到端 HTTP 与 CLI 均验证过（新原因字段随事件与响应透出）。

**遗留（下一轮候选）**：
- 序列 / 趋势问句（"第一到第四季度是连续增长吗"）仍无执行器，明确拒答（#6）；
- 拒答原因的**中文表述**：现在的原因文本是英文（内部诊断口径），面向用户的转述由
  Agent 的提示词负责，中文化可以放到 RAG 侧做一层映射；
- `/metrics` 仍是进程内指标，多 worker 需要外部汇总（同 sqlite 会话锁的约束）。

### 阶段三：回归护栏与清理（#2 #3）

**#2 拒答原因可回归**：用例新增可选字段 `expected_failure_reason`（原因片段），
`demo/cases.py` 校验其合法性（非空字符串、只能给非 success 用例），
`test_demo.py` 断言失败报告的 `detail` 里确实包含它；
`react-agent eval` 增加第四项指标「原因」（`reason_accuracy`），
成功用例额外要求"没有失败报告"。

已声明期望原因的拒答用例：缺年份（2027年第一季度）、缺季度（2024年第一季度）、
合同缺地址与违约金比例（值型检查未命中）。「一句挑两个极值」那条**没有**声明期望原因——
它在确定性嵌入下可能先被分数门槛拦下、在语义嵌入下才走到歧义检查，
原因随后端变化，断言它只会制造假失败。

**#3 删死配置**：`Settings.enable_memory` 是旧项目遗留的开关，没有任何消费方，
只有一条测试在断言它存在。已删除该字段与对应断言（改用 `enable_rerank` 验证环境变量覆盖）。

**顺带记录一条使用约束**（本轮实测踩到）：评测与服务共用同一个 SQLite 库（单写者），
`react-agent eval` 与 `react-agent serve` 同时跑会互相抢写锁——每次写入等 30 秒，
表现像"卡死"。已在 README 的评测段落写明"先停掉 serve 再评测"。

### 阶段二：失败原因贯通（#1）

**问题**：门控 / 两跳 / 区间比较算出来的具体原因（"缺第三季度的研发费用"、
"第二跳问的是 2024 年，与胜出实体 2025 Q3 冲突"）在 `FailureAttributor` 里被压成
按失败类型写死的通用 `root_cause`，MCP 与 Agent 侧只能看到"证据不足"——
用户拿到的是一句废话，而原因其实早就算出来了。

**做法**（贯通一条链，每一环都保留原文）：

```text
EvidenceDecision.reason（含问句原写法的时间短语）
  → FailureReport.detail（新增字段，root_cause 保持通用表述用于聚合统计）
  → 落库（failure_reports / failure_report_history 新增 detail 列 + 轻量迁移）
  → MCP knowledge_search 契约新增 reason
  → Agent knowledge_result 事件新增 reason（预算紧张时的骨架也保留它）
  → 提示词与运行时约束：拒答时转述这个原因，不要只说「证据不足」
```

**涉及文件**：`schemas.py`、`failure_attribution.py`、`db.py`（新增 `_apply_migrations`
轻量迁移：SQLite 的 `CREATE TABLE IF NOT EXISTS` 不会给已有表加列）、
`repositories.py`、`mcp_server.py`、`textutil.py`（新增 `temporal_phrases`）、
`evidence.py`（原因里带"2027年第一季度"而不是内部 token "Q1"）、
`agent.py`、`prompts.py`、`tool_dispatch.py`。

**为什么 detail 与 root_cause 分开**：前者回答"这一次到底缺什么"（给人看），
后者回答"这类失败意味着什么"（给聚合统计看）。混在一起，两边都变差。

**验证**：新增用例覆盖「报告携带具体原因」「校验失败携带第一条问题原文」
「MCP 契约含 reason」「Agent 事件含 reason」「时间原因带问句原写法」。

**遗留**：`/metrics` 仍未统计 RAG 侧路由分布与拒答原因（见 #5，下一阶段评估）。

---

## v0.6 — 测试结构整理与验收（进行中）

### 阶段：测试按域合并

原来 35 个（RAG）+ 19 个（Agent）测试文件里有一半是"一个文件测一个函数"的碎片，
读起来像自动生成的分片。现在按**域**合并，文件名即测试边界：

```text
packages/rag/tests/            packages/agent/tests/
  test_reasoning.py              test_agent_core.py
  test_retrieval.py              test_serving.py
  test_ingestion.py              test_cli.py
  test_answer_verification.py    test_budget.py
  test_workflow.py               test_memory_budget.py
  test_serving.py                test_sqlite_budget.py
  test_infra.py                  test_usage.py
  test_evaluation.py             test_evaluation.py
  test_demo.py
```

**删了什么**（有依据，不是凭感觉砍）：

| 动作 | 依据 | 影响 |
|---|---|---|
| 48 条按用例参数化的"答案可溯源"检查合并为 1 次遍历 | 数据一致性检查，失败信息里已带 case id，不需要 48 个节点 | 424 → 377 |
| 删除 1 条对称用例（`same("X200","星辰 X200")` 与反向） | 比对实现是对称的（`sorted`），两条走同一分支 | 377 → 376 |

**没删什么，以及为什么**：

- 用 AST 比对全部 587 个测试的**断言签名**，9 组"签名相同"的测试逐组看过——
  它们输入不同、走的是不同分支（值型检查 / 分差门槛 / 多要素豁免…），删掉就丢覆盖率；
- 用 `--cov-context=test` 统计"独享代码行"：330 个测试没有独享行。这不是冗余——
  参数化用例本来就走同一段代码，区别在断言；
- 后端镜像用例（内存 vs sqlite vs redis）保留：它们测的是不同实现。

**结果**：RAG 376 passed / 覆盖率 **91%（不变）**；Agent 162 passed、1 skipped /
覆盖率 **69%（不变）**；文件数 35→10、19→8。

### 阶段：整体验收（作为简历项目）

**结论：达标。** 判定口径是"能不能让陌生工程师在 10 分钟内判断你做过什么、做得怎么样"，
逐项核对如下。

| 维度 | 事实 | 评价 |
|---|---|---|
| 规模 | 源码 15.9k 行、测试 7.2k 行（0.45），48 条端到端用例 | 中大型，非玩具 |
| 可运行性 | `uv sync` + `react-agent serve` 一条命令起服务（自动建演示库），免 Redis、免云依赖 | 强 |
| 测试 | RAG 376 passed / 覆盖率 91%；Agent 166 passed·1 skipped / 核心模块 83% | 强 |
| 工程质量 | ruff check + format 全绿；CI 跑 lint + 两套测试 + 覆盖率 | 已补齐 |
| 对外接口 | MCP 工具、HTTP `/invoke` `/stream` `/metrics`、OpenAI 兼容 `/v1/chat/completions`、内置 Web UI、CLI | 覆盖面广 |
| 文档 | README 20 章、两个包各自的 README、CHANGELOG、答案契约文档 | 完整 |
| 技术亮点 | ① 派生数值只能"重算"校验；② 确定性推理层（比较/两跳/区间/排名）而非让 LLM 算数；③ 拒答原因贯通到用户；④ 评测与回归共用同一套判据 | 有辨识度 |

**加分项**：失败原因分层（`detail` vs `root_cause`）、门控阈值按嵌入后端自适应、
`/metrics` 的 `knowledge` 段（答了还是拒了）、轻量列迁移。

**仍欠的（不影响达标，按性价比排序）**：

1. **部署形态**：没有 Dockerfile / compose，换机器要装 Ollama 与 Python；
2. **多用户与鉴权**：SQLite 单写者、无鉴权——定位是"个人/小团队本地知识库"，写清楚比硬做更重要；
3. **覆盖率洼地**：`reflection.py` 78%、`mcp_client.py` 61%、`openai_compat.py` 47%
   （兼容层主要是 SSE 编排，已补契约形状测试）；
4. **效果数据**：48 条自建用例 + 两种嵌入的通过率有记录，但缺"人工标注集上的召回/精确率"。

**定位一句话**：一个**可溯源优先**的本地 RAG + ReAct Agent —— 答案必须能回查原文，
算出来的数字必须能重算复现，答不出时要说清缺什么。

### 阶段：修复比较类问题的负分数误杀

验收时用降级嵌入（Ollama 不可用）跑评测发现一条回归：`哪个季度毛利率最高` 被判 abstain，
原因是「best dense score -0.004 is below threshold 0.000」。

上一轮把比较类的分数门槛改成 `0.0` 是错的：**归一化余弦可以为负**，
任何正阈值（含 0）在降级嵌入下都会把正确答案拦掉。正确做法是这类问题**根本不看分数门槛**——
相关性由确定性比较器判定，凑不齐两个可比取值它就不作答。

改动：删除 `comparison_min_score` 这个配置（连同容器里的两份默认值），
门控对比较/两跳/区间比较直接跳过分数检查；补一条回归用例（负分数 + 比较问句 → ANSWER，
负分数 + 普通问句 → RETRY）。降级嵌入下评测恢复 **48/48**。

### 阶段：注释规范化

验收通过后做的收尾，**只动注释与文档串，不改行为**（改完 376 + 166 测试全绿）：

| 动作 | 范围 | 说明 |
|---|---|---|
| 中文术语统一用「」 | 31 个文件、206 处 | 原来混用 ASCII 双引号与「」，同一段注释里两种写法并存 |
| 去掉回顾式叙事 | `delta` / `comparison` / `factcheck` / `answer` 的模块 docstring | "为什么单独一层：""旧实现…"这类演进叙述移到 CHANGELOG，docstring 只留职责与机制 |
| 收敛口语化强调 | 全局 | "其实/说白了/千万不要/绝不会/坑："→ 陈述句；感叹号收敛为句号 |
| 约定写进 README | 新增「代码风格」一节 | 避免以后再漂移 |

**做法**：用 `tokenize` 只取 COMMENT，用 `ast` 取 docstring 行区间——
两次尝试的结果说明"整文件正则替换"会吃掉 `"""` 定界符与缩进，
所以限定在注释 token 与 docstring 行范围内，语法与行为都不受影响。

---

## v0.4 — 多跳 / 区间比较 / 实体识别（已交付）

| 阶段 | 内容 | 提交 |
|---|---|---|
| A20 | 比较结果可读化（结论 + 全部候选明细）、两跳问答（比较定实体 → 取该实体另一属性） | `df6ec3e` |
| A21 | 多跳收口：实体别名归一、多属性第二跳、时间冲突拒答、复合极值歧义拒答 | `5b1bd52` |
| A22 | 区间比较（差值 + 百分比 + 可重算校验）、机构/产品实体识别 | `1882636` |
| A23 | 排名区间比较（第一名 vs 第二名）、产品实体两级比对（品牌 + 型号） | `11c5f00` |

交付时的能力边界：

- 支持：跨片段比较（极值）、两跳（比较 → 取值）、区间比较（两点 / 排名）、
  实体归一（季度、机构、产品）；
- 派生结论（差值、百分比）**不走字面校验**，改由 `DeltaClaimVerifier` 从引用片段重算；
- 明确拒答：单位不可比、基期为零或为负、同一实体、多指标、歧义问句、库外问句；
- 已知不支持：三点以上的序列 / 趋势问句（见 v0.5 审计 #6）。

基线：`packages/rag` 422 passed、`packages/agent` 160 passed / 1 skipped、
`react-agent eval` 48/48（Ollama `qwen3-embedding:0.6b` 与确定性嵌入各跑一遍）。
