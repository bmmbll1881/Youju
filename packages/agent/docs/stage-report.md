# MCP 增强型证据约束 ReAct Agent · 阶段汇报

> 涉及仓库
> - **当前**：单仓库 `react-rag-agent`（uv workspace，`packages/agent` + `packages/rag`）。
>   本汇报文件随 Agent 代码迁入 `packages/agent/docs/`，历史记录 A1–A6 描述的是迁移前的两仓库阶段。
> - 迁移前：Agent 侧 `text-ReAct-agent`、RAG 侧 `evidence-reflective-trace-rag`
>   （GitHub: `bmmbll1881-creator/*`，master）。两个原仓库的提交历史保持不变，本次是复制而非改写。
>
> 方案文档：`docs/mcp-rag-integration-plan.md`
>
> 最新进展见文末 **A7：合并为 monorepo 并落地 P0 个人使用改造**。

---

## 一、项目目标

把已有两个项目合并为一个可演示、可讲解的完整系统：

```
ReAct Agent（任务规划 / 工具编排）
├── read_file / write_file          ← 本地工作区
└── knowledge_search                ← MCP stdio
        │
        ▼
Evidence Reflective RAG MCP Server
        │
        ▼
RAG Graph：retrieval → evidence gate → reflection → generation
           → verification → failure attribution
```

三条不可妥协的设计约束：

1. **进程边界**：RAG 独立进程，通过 MCP 协议暴露，不进程内耦合。
2. **证据门控不可绕过**：RAG 返回 `abstain` / `clarify` / `verification_failed` 时，Agent 不得凭常识补答案。
3. **引用可追溯**：答案保留 `[S1]` 引用，并保留 `run_id` 可回查完整 Trace 与失败归因。

---

## 二、阶段进度

| 阶段 | 内容 | 状态 | 验收证据 |
|---|---|---|---|
| 0 | RAG 侧 Agent 契约（`knowledge_search` / `rag_health`） | ✅ 完成 | RAG 124 passed；真实 stdio 四场景实测 |
| 1 | Agent 侧异步工具链（同步/异步工具混跑） | ✅ 完成 | Agent 82 passed；`demo.run_demo` 行为不变 |
| 2 | MCP Client + 最小闭环 | ✅ 完成 | 联合 Demo 13/13 通过（真实子进程 + 真实 LLM） |
| 3 | 约束强化与可观测（abstain 硬约束、SSE 事件、lifespan） | ✅ 完成 | 102 passed；真实 MCP 下 health=ready、可回查 run_id |
| 4 | 联合 Demo、集成测试、文档与简历 | ✅ 完成 | 21/21 联调断言；两端测试数据统一到 `demo/cases.json` |

---

## 三、已完成内容明细

### 3.1 阶段 0：RAG 侧 Agent 契约

改动文件：

| 文件 | 内容 |
|---|---|
| `src/evidence_reflective_rag/mcp_server.py` | 新增 `knowledge_search`（别名/名称/ID 解析 + 四态 status + citations/evidence 装配）、`rag_health`；容器改为可注入并支持启动预热 |
| `src/evidence_reflective_rag/repositories.py` | 新增 `list_knowledge_bases()` |
| `src/evidence_reflective_rag/config.py` | 新增 `kb_aliases` / `default_kb`（`RAG_KB_ALIASES` / `RAG_DEFAULT_KB`） |
| `tests/test_mcp_server.py` | 14 个契约测试（直接调用函数，不启子进程） |
| `README.md` | 新增「作为 MCP Server 使用」章节 |

返回契约（`status` 只有 `success` 携带 `answer` / `citations`）：

```json
{
  "status": "success | clarify | abstain | verification_failed | error",
  "knowledge_base": "contract",
  "knowledge_base_id": "kb_...",
  "answer": "任一方提前终止合同，应按照合同约定承担违约责任。 [S1]",
  "citations": ["S1"],
  "route": "success",
  "run_id": "run_...",
  "failure_type": null,
  "evidence": [{"citation_id": "S1", "chunk_id": "chunk_...", "score": 0.376, "preview": "..."}],
  "message": null
}
```

真实 stdio 实测（`RAG_DATA_DIR=demo/data`，别名经环境变量注入）：

| 问题 | status | 关键输出 |
|---|---|---|
| 2025Q3 营业收入和净利润（financial_report） | success | `...100万元，净利润为20万元。 [S1]` |
| 提前终止是否承担违约责任（contract） | success | `[S1] [S2] [S3]`，score 0.376 / 0.120 / 0.034 |
| 合同是否规定自动续约期限（contract） | success | `合同未约定自动续约期限。 [S1]` ← **陷阱场景，success ≠ 肯定回答** |
| 合同违约金比例是多少（contract） | abstain | `failure_type=insufficient_coverage`，answer=null |

### 3.2 阶段 1：Agent 侧异步工具链

| 文件 | 内容 |
|---|---|
| `config.py` | 新增 `MAX_OBSERVATION_CHARS` |
| `tools.py` | 拆 `LOCAL_TOOL_REGISTRY` / `MCP_TOOL_SPECS` / `TOOL_REGISTRY`；`execute_tool` 只服务本地工具 |
| `tool_dispatch.py`（新） | `execute_tool_async`（本地工具走线程池）+ `format_observation`（JSON 序列化 + 三级收缩） |
| `prompts.py` | `build_system_prompt()` 由注册表生成；知识库规则按需出现 |
| `agent.py` | `ToolExecutor = str \| Awaitable[str]`；`_run_tool()` 协程分流 + awaitable 兜底；`_tool_timeout()`；默认执行器改为异步 |
| `tests/test_async_tools.py`（新） | 16 个用例 |

关键修复（都是跑出来才发现的）：

1. **协程静默空转**：原 `to_thread(tool_executor)` 遇到 async 执行器会返回 coroutine，被 f-string 成 `<coroutine object ...>`，不报错也不退化。改为 `inspect.iscoroutinefunction` 分流，并在线程返回值上补 awaitable 兜底（覆盖 `partial` 与 async `__call__`）。
2. **提示词双花括号泄漏**：模板用 `.replace()` 占位，`{{"键": "值"}}` 会原样输出给模型。已修正并加回归测试。
3. **JSON 硬截断产生非法 JSON**：截断落在字符串中间会得到 `Unterminated string`。改为三级收缩（裁 evidence → 清 evidence → 标量骨架），任何一级都保证合法 JSON。

---

## 四、待完成事项

### P0 · 打通最小闭环

| # | 事项 | 状态 |
|---|---|---|
| 1 | 安装 `mcp` 依赖，补 `RAG_MCP_*` 配置（观测上限 2000、MCP 超时 60s） | ✅ |
| 2 | `mcp_client.py`：`RagMcpClient`（`AsyncExitStack` 管 stdio + session） | ✅ |
| 3 | `knowledge_backend.py`：Protocol + Mcp / Stub / Null | ✅ |
| 4 | 注册 `knowledge_search` 到 `MCP_TOOL_SPECS`，分派层路由 + 分工具超时 | ✅ |
| 5 | `demo/run_integrated_demo.py` 联合 Demo 与联调 | ✅ 13/13 |

### P1 · 质量与约束

| # | 事项 | 状态 |
|---|---|---|
| 6 | `abstain` / `clarify` / `verification_failed` 的**代码级** reminder | ✅ |
| 7 | `knowledge_result` SSE 事件（run_id / route / citations） | ✅ |
| 8 | `api.py` lifespan 启停 + `/health` 返回 mcp 状态 | ✅ |
| 9 | 并发信号量 + `workers=1` 约束写入文档 | ✅ |
| 10 | bridge 单测（Stub，14 例）+ 集成测试（1 例真起子进程） | ✅ |

### P2 · 收尾

| # | 事项 | 状态 |
|---|---|---|
| 11 | 5 个演示场景脚本化（含"自动续约"陷阱场景） | ✅ |
| 12 | README：架构图、事件/约束流程图、已知限制 5 条 | ✅ |
| 13 | `.env.example` 补 `RAG_MCP_*` 与 `RAG_KB_ALIASES` | ✅（A2 完成） |
| 14 | 简历措辞按实测数据核对 | ✅ |
| 15 | 两端测试数据统一到 `demo/cases.json` | ✅ |

### 已知限制（待写入 README）

- 抽取式答案会把所有命中 chunk 的首句拼接，answer 中存在低分噪音（已通过 `score` 暴露供上层裁剪）。
- `route=success` 不代表肯定结论（"合同未约定…" 也是 success）。
- RAG 侧 SQLite 单锁串行，`knowledge_search` 有效并发约 1~2。
- `uvicorn` 必须 `--workers=1`，否则会拉起多个 MCP 子进程。
- MCP stdio 走本机管道，无鉴权；若改 HTTP transport 需补鉴权。

---

## 五、变更记录

> 每完成一部分在此追加一条，最新在最上方。

### 2026-10-29 · A1 提交并推送既有改动

- **RAG 仓库**
  - `0cfdf38 chore: 同步本地在研改动（检索/图/评估/RAGAS）` — 提交此前未入库的 15 个文件（`evaluation/*`、`graph.py`、`models.py`、`ingestion.py`、`db.py`、`evidence.py`、`pyproject.toml`、`uv.lock` 等）。
  - `64a6709 feat(mcp): 新增面向 Agent 的 knowledge_search 契约工具` — 阶段 0 成果，含 `mcp_server.py`（此前从未入库）、`README.md`、`demo/`、`tests/test_mcp_server.py`。
  - 已推送 `3b70be2..64a6709`。
- **Agent 仓库**
  - `ab5f0ec feat(tools): 支持同步与异步工具混跑` — 阶段 1 成果，含 `tool_dispatch.py`、`tests/test_async_tools.py`、方案文档。
  - 已推送 `6360a88..ab5f0ec`。
- 两个仓库工作区均已干净。

### 2026-10-29 · A2 依赖与环境补全

- `requirements.txt`：新增 `mcp>=1.0,<2.0`；因 mcp 传递依赖会把 starlette 顶到 1.x（与 fastapi 0.115 的 `<0.42` 冲突），显式固定 `starlette==0.41.3`、`sse-starlette<3`；`pydantic` 由 2.10.6 升至 2.14.1（mcp 要求 `>=2.11`）。
- 安装结果：`mcp 1.30.0` / `fastapi 0.115.6` / `starlette 0.41.3` / `sse-starlette 2.4.1` / `pydantic 2.14.1`，`mcp.server.fastmcp` 与 `mcp.client.stdio` 导入正常，82 passed。
- `config.py`：新增 9 项 `RAG_MCP_*` 配置（含 `_validate_rag_mcp`：启用但路径缺失/不存在时启动即失败）；`MAX_OBSERVATION_CHARS` 默认 4000 → **2000**；`RAG_MCP_TOOL_TIMEOUT` 默认 **60s**。
- `agent.py`：`_tool_timeout()` 改为按工具取值——本地工具 `TOOL_TIMEOUT`，MCP 工具 `RAG_MCP_TOOL_TIMEOUT`。
- `.env.example` 补齐 `MAX_OBSERVATION_CHARS` 与 9 项 `RAG_MCP_*`。
- 说明：本地 `.env` 未改动（用户拒绝了内容共享），联调时由 Demo 脚本与命令行环境变量注入。

### 2026-10-29 · A3 阶段 2（P0）完成：MCP Client 打通最小闭环

**新增文件**

| 文件 | 内容 |
|---|---|
| `mcp_client.py` | `RagMcpClient`：`AsyncExitStack` 管 stdio + ClientSession，`start()` 完成握手与必需工具校验，`call_tool()` 归一化 `structuredContent` / JSON 文本 / 纯文本三种返回，`close()` 逆序释放 |
| `knowledge_backend.py` | `KnowledgeBackend` Protocol + `McpKnowledgeBackend`（信号量限流）/ `StubKnowledgeBackend`（测试替身）/ `NullKnowledgeBackend`（未启用降级）；模块级 `set_backend` / `get_backend` |
| `demo/run_integrated_demo.py` | 两段式联调：A 链路自检（不依赖 LLM）+ B 端到端 4 场景 |

**改动文件**

| 文件 | 内容 |
|---|---|
| `tools.py` | 新增 `KnowledgeSearchInput`（`question` 必填、`knowledge_base` 可选，不枚举别名）；注册到 `MCP_TOOL_SPECS` |
| `tool_dispatch.py` | 新增 `_MCP_HANDLERS` 路由表，`execute_tool_async` 返回 `str \| dict` |
| `prompts.py` | 知识库规则增加「可用知识库」清单与「按主题选库」要求，别名由 `RAG_MCP_KB_ALIASES` 生成 |
| `tests/test_async_tools.py` | 新增 6 例（工具注册、backend 路由、disabled、observation JSON、别名提示、无 MCP 工具时规则消失） |

**联调过程中发现并修复的真实问题**

1. **依赖链冲突**：`mcp` 默认拉 `sse-starlette 3.x` → `starlette 1.10` → 与 `fastapi 0.115.6`（要求 `<0.42`）冲突。固定 `starlette==0.41.3` + `sse-starlette<3` 后正常。
2. **Agent 一律使用默认知识库**：首次联调 4 个任务全部查 `financial_report`，合同问题靠"碰巧拒答"通过，掩盖了选库错误。原因是提示词只说了 `knowledge_base` 存在，没说有哪些库。补上别名清单与选库规则后，合同任务稳定切到 `contract` 并拿到 `success` + `[S1]`。

**联调结果（真实 MCP 子进程 + 真实 DeepSeek）**

```
MCP 已连接，工具：['rag_query','rag_retrieve','rag_run_detail','knowledge_search','rag_health']

[PASS] rag_health 报告知识库就绪          ready=['财务报告', '合同条款']
[PASS] 财务问答 status=success 且含 [S1]  citations=['S1'] run_id=run_24a5...
[PASS] 财务问答 evidence 带 chunk_id/score score=0.529
[PASS] 无证据问题 status=abstain           failure_type=insufficient_coverage
[PASS] run_id 可回查完整 Trace            stages=[query_received,retrieval,evidence_gate,answer_generation,answer_verification]

任务1 财务 → success，答案保留 [S1]
任务2 合同 → 自动切库 contract，success，保留 [S1][S2]
任务3 违约金 → abstain，明确说明证据不足，未编造比例
任务4 本地文件 + 知识库 → read_file 1 次 + knowledge_search 1 次，区分「本地材料」与「知识库证据」

合计 13/13 通过
```

**回归**

- Agent：88 passed（原 82 + 新增 6），`ruff check` 仅剩 `demo/run_demo.py`、`demo/memory_budget.py` 的 6 条历史告警。
- RAG：124 passed。
- `python -m demo.run_demo` 本地工具链路行为不变。

### 2026-10-29 · A4 P1 完成：约束强化与可观测

**改动/新增**

| 文件 | 内容 |
|---|---|
| `tool_dispatch.py` | 新增 `_STATUS_CONSTRAINTS` 与 `constraint_for(payload)`：abstain / clarify / verification_failed / disabled / error 五种状态的运行时约束文本，带 `run_id` |
| `agent.py` | `_execute_action` 在非 success 时把 `[系统约束]` 追加到 observation（代码注入，不依赖提示词）；新增 `knowledge_result` 事件 |
| `api.py` | 新增 `lifespan`：启动时按配置拉起 MCP 子进程并注入 backend，退出时逆序关闭；`/health` 返回 `{"status":"ok","mcp":"ready|disabled|error: ..."}`；MCP 启动失败降级而非整站不可用 |
| `tests/test_mcp_bridge.py` | 新增 15 例：约束注入 3 例、状态覆盖参数化 4 例、事件 3 例、错误/超时 2 例、API 生命周期 3 例、真集成 1 例（默认 skip） |
| `demo/run_integrated_demo.py` | 事件采集改读 `knowledge_result`，不再解析带约束尾巴的 observation 文本 |
| `README.md` | 新增「MCP 知识库集成」与「并发与部署约束」两节 |

**关键设计**

- **约束是历史里的真实文本，不是提示词**：`abstain` 时下一轮 observation 末尾固定追加
  `[系统约束] 知识库返回 abstain（证据不足）。不得基于常识或推测补充答案…（run_id=...）`。
  联调里模型在拒答回答中主动引用了该 `run_id`，说明约束确实进了上下文。
- **超时分级可验证**：单测同时 monkeypatch `TOOL_TIMEOUT=30` 与 `RAG_MCP_TOOL_TIMEOUT=0.01`，
  证明 MCP 工具走的是后者。
- **降级不掩盖**：MCP 起不来时服务仍返回 200，但 `/health` 明确 `error: ...`，不假装 ready。

**验证**

```
pytest -q                                      102 passed, 1 skipped（集成用例默认跳过）
RAG_INTEGRATION=1 pytest -k real_mcp            1 passed（真实子进程 3.66s 内完成握手+查询）
ruff check .                                    仅剩 demo/ 下 6 条历史告警
TestClient(api.app) 真实 MCP 启动             health={'status':'ok','mcp':'ready'}
                                              backend=McpKnowledgeBackend
                                              退出后 backend=NullKnowledgeBackend（无 cancel scope 报错）
python -m demo.run_integrated_demo             13/13 通过
```

**联调回归中的一个坑**：约束追加到 observation 后，Demo 原先「解析 observation 前缀 JSON」的采集逻辑失效，
两次 FAIL 其实是**检查器坏了**而不是行为坏了。改为消费 `knowledge_result` 事件后恢复 13/13——
这也顺带证明该事件对可观测性的必要性。

### 2026-10-29 · A5 P2 完成：测试数据统一、文档收尾

**测试数据统一（核心改动）**

新增 `evidence-reflective-trace-rag/demo/cases.json` + `demo/cases.py`，作为**两端唯一数据源**：

```json
{
  "documents": [{"alias": "financial_report", "name": "财务报告", "filename": "financial_report.md"}, ...],
  "cases": [
    {"id": "finance_revenue", "knowledge_base": "financial_report", "question": "...",
     "expected_route": "success", "expected_answer": "... [S1]", "expected_citations": ["S1"],
     "agent_task": "..."},
    {"id": "contract_penalty_ratio", "expected_route": "abstain", "expected_failure_type": "insufficient_coverage", ...}
  ]
}
```

消费方收敛为 4 处，全部读同一份：

| 消费方 | 用途 |
|---|---|
| `demo/seed_demo.py` | 文档定义（`DOCUMENTS` 由 cases.json 生成） |
| `demo/run_demo.py` | 演示问题列表（原硬编码 6 条 → 改为读取） |
| `tests/test_demo.py` | 预期路由/答案断言 + **答案事实回溯校验**（答案必须能在源文档中原样找到） |
| Agent `demo/run_integrated_demo.py` + `tests/test_mcp_bridge.py` | 联调用例与真集成断言 |

用例从 6 条扩到 7 条，新增 `contract_penalty_ratio`（拒答正例）；新增 `contract_renewal_trap` 的 `note` 字段，明确"route=success 但答案是否定事实"的陷阱语义。

**其它改动**

- `demo/run_integrated_demo.py`：改为数据驱动（`--cases` 可指定路径）；A 段遍历全部 7 条用例，B 段跑 5 个场景（财务、合同成功、拒答、陷阱、本地文件联合），断言由用例预期生成。
- `README.md`：补充事件/约束流程图与「已知限制」5 条。
- RAG `README.md`：说明 `demo/cases.json` 是数据单一来源。
- 方案文档第 11 节简历措辞按实测数据重写。

**验证（本轮全量）**

```
RAG：   pytest -q                     132 passed
        demo/seed_demo + run_demo      7 条用例全部按预期路由
Agent： pytest -q                     102 passed, 1 skipped
        pytest -q + RAG_INTEGRATION=1  1 passed（真子进程 + 共享用例断言）
        ruff check .                   仅剩 demo/ 下 6 条历史告警
        demo.run_demo                  本地工具链路不变
        demo.run_integrated_demo       21/21 通过（9 项链路自检 + 12 项端到端）
```

**统一数据后的一个直接收益**：A 段自检从"抽查 4 条"变成"覆盖全部 7 条用例"，
其中 `contract_termination` 这类多 chunk 命中会返回 3 行答案——断言改为"预期事实片段包含在答案中 + 引用 ID 全部出现在答案里"，
既能容忍抽取式噪音，又能抓住"事实错位"和"引用丢失"两类真问题。

### 2026-10-29 · A6 存量告警清理与整理

**静态检查归零**

| 仓库 | 清理前 | 清理后 | 处理方式 |
|---|---|---|---|
| RAG | 46 | **0** | `ruff --fix` 自动修 53 项（导入排序、`Dict→dict`、`Optional→| None`、`datetime.UTC` 等），手工修 5 项 |
| Agent | 6 | **0** | `demo/memory_budget.py` 的 `Self` 注解、`demo/run_demo.py` 的 `collections.abc.Iterator` / `TimeoutError` / 去掉已 ignore 的多余 noqa |

手工修 5 项的判断依据（都不是"加 noqa 了事"）：

- **`B008`（`UploadFile = File(...)`）**：FastAPI 的声明式默认值，属误报。在 `pyproject.toml` 里配
  `[tool.ruff.lint.flake8-bugbear] extend-immutable-calls = ["fastapi.File", ...]`，从规则层面消除，
  而不是逐行 noqa。
- **`BLE001`（3 处 blind except）**：反射重写失败、LLM 调用失败、远端 embedding 失败——异常类型不可穷举，
  且**必须**降级而不是冒泡。保留捕获范围，逐处加 `# noqa: BLE001` 并写明"必须降级"的理由。
- **`RUF012`（可变类属性）**：`_STRATEGY_MAPPING` 改注 `ClassVar[dict[...]]`，语义更准确。

**其他整理**

- 两个 `pyproject.toml` 补 ruff 配置：RAG 新增 `target-version = "py311"`、`line-length = 100` 与
  `exclude`（`.pytest-db-final`、`demo/data` 等本地产物）；Agent 补 `exclude`（`.backup`、`.test-tmp`）。
  此前每次跑 ruff / `git status` 都会因 ACL 受限目录报 `拒绝访问`，现在消失。
- `.gitignore` 增补测试产物目录，消除 `git status` 的权限告警噪声。
- **README 时效性**：
  - Agent：项目结构补 `tool_dispatch.py`、`knowledge_backend.py`、`mcp_client.py`、`prompts.py`、`docs/`；
    Python 版本 3.10+ → 3.11+（`asyncio.timeout`）；补 `uv pip install` 与真集成测试命令。
  - RAG：安装段补 `uv` 方式；测试段写明 132 项、`ruff check .` 零告警、以及 `cases.json` 的事实回溯校验。

**验证**

```
RAG：  ruff check .           All checks passed
       pytest -q              132 passed
       compileall src demo tests / demo.run_demo    ok / 7 条路由符合预期
Agent：ruff check .           All checks passed
       pytest -q              102 passed, 1 skipped
       demo.run_demo / demo.run_integrated_demo    行为不变 / 21/21
```

---

### 2026-10-30 · A7 合并为 monorepo 并落地 P0「个人使用」改造

**背景**：A1–A6 阶段两端是两个独立仓库/两个 venv，`.env` 里写死 `E:/PycharmProjects/...`
绝对路径，在线模式强依赖 Redis，启动要记多条命令。按"方案 A"新建单仓库
`react-rag-agent`，用 `git archive` 把两端已提交源码完整复制进去（不带 `.git`/`.venv`/`.env`/
数据），再在新仓库内落地 P0。两个原仓库保持原样，未删除、未改写。

**结构改造**

- 根 `pyproject.toml` 定义 uv workspace：`members = ["packages/agent", "packages/rag"]`，
  根以 virtual 项目显式依赖两个成员（配 `[tool.uv.sources] workspace = true`），
  因此**默认 `uv sync` 一次就把两端装进同一个 `.venv`、解析到唯一一份 `uv.lock`**。
- Agent 由扁平模块改用 setuptools `py-modules` 打包，注册 `[project.scripts] react-agent`；
  既有 `from config import ...` 等顶层导入保持不变，测试零改动即可通过。
- dev 依赖组（pytest/pytest-asyncio/pytest-cov/ruff + ragas 评测全家桶）统一提升到根，
  评测不再需要单独 `--extra evaluation`。删除两个子项目各自的旧 `uv.lock`。

**P0 四项**

| 项 | 实现 | 效果 |
|---|---|---|
| P0-1 消除绝对路径 | `config.py` 新增 `_find_repo_root()`；`RAG_MCP_PYTHON` 默认 `sys.executable`，`RAG_MCP_PROJECT`/`DATA_DIR`/`WORKSPACE` 按仓库结构推导；显式 env 仍优先 | 全仓库 grep 旧盘符 **0 命中**，换机器零改动 |
| P0-2 Redis 可选 | `budget.py` 新增 `MemoryStore`/`MemoryBudget`/`_MemoryLock`（线程安全，模拟 Redis 最小接口）；`StepBudget` 按 `SESSION_BACKEND` 选择，默认 `memory`；保留 `RedisBudget` 与 `redis.from_url` 接口 | 在线 API **免 Redis**；原 Redis 测试靠 autouse fixture 切到 redis 仍全绿，新增 `test_memory_budget.py` 覆盖内存路径 |
| P0-3 一键启动 | 新增 `react_agent_cli.py`：`serve` 首跑自动调用 RAG 侧唯一 seed 逻辑建演示库后起 uvicorn（单 worker）；另提供 `ask`（不起服务直接跑一次 ReAct）、`doctor`（自检，含实测拉起 MCP 子进程） | `uv run react-agent serve` 一条命令可用 |
| P0-4 通用文档导入 | `ingest <path> --kb NAME`：复用 RAG `Container`/`IngestionService`，支持单文件/目录、`.md/.markdown/.txt` 校验、按文件名+sha256 去重、重建并激活索引 | 实测自建库 `mykb` 可被 MCP `knowledge_search` 检索到，答案带 `[S1]` |

附带修 `doctor` 自检顺序 bug（首跑会先误报"数据未初始化"再 seed），统一根 `.env.example`
（无绝对路径、`SESSION_BACKEND=memory`）与根 README；两个子项目 README 加迁移指引并修正
过时的"单独 uv sync / 需要 Redis"描述。

**验证**

```
uv sync                         一次装齐两端 + 测试 + 评测，单一 .venv / uv.lock
ruff format --check . / check .   96 files formatted / All checks passed
Agent  pytest -q                107 passed, 1 skipped
RAG    pytest -q                132 passed
真实 MCP 集成测试 (RAG_INTEGRATION=1)   PASSED（ListToolsRequest + CallToolRequest）
doctor --full                    全部就绪（依赖/LLM/会话后端/数据/子进程握手）
serve 等价冒烟 (TestClient)      /health -> mcp: ready；POST /invoke -> 200「正常」（免 Redis）
ask 端到端                       LLM 决策调用 knowledge_search -> 100万元 [S1]
ingest                           建库/激活索引/去重/检索 全部通过
git init + commit 55ffe0f       113 文件；.env / data / workspace 均未入库
```

**待办**：删除两个原仓库的 `.venv`（约 413M，可 `uv sync` 重建）以释放空间——
需在新仓库确认无误后由用户确认再操作。P1/P2（错误可读化、会话持久化、Web UI、
真实语义嵌入、成本面板）见根 README「已知边界」。

---

### 2026-10-30 · A8 P1 深化：错误可读化 + 会话持久化

**1. 错误可读化（原 P1 第一项）**

`/invoke` 与 SSE `/stream` 原先把所有异常统一吞成 `500 server error`，个人使用完全无法自助排障。
新增 `api.py::_classify_error()`，把内部异常翻译为「HTTP 状态码 + 明确原因 + 修复建议」，两端共用：

| 场景 | 状态码 | 提示要点 |
|---|---|---|
| 缺 `DEEPSEEK_API_KEY` / `CHAT_URL` | 500 | 在仓库根 .env 填写后重启 |
| `httpx.HTTPStatusError` 401/403 | 502 | API Key 无效或无权限 |
| 429 | 429 | 限流或额度不足 |
| 其他 HTTP 错误 | 502 | 带原始状态码 |
| `ConnectError` | 503 | 网络不可达 / CHAT_URL 写错 |
| `ReadTimeout`/超时 | 504 | 调大 `LLM_TIMEOUT` |
| `BudgetExceeded` | 429 | 调大 `MAX_STEPS` |
| `MaxStepsExceeded` | 400 | 简化或拆分任务 |
| `McpStartupError`/`McpToolError` | 503 | 提示跑 `doctor --full` |
| 未知异常 | 500 | 保留原始消息（不再丢弃） |

实测 11 种失败场景分类全部正确。SSE 的 error 事件同步带上 `status` 字段，与普通接口一致。

**2. 会话持久化：新增 sqlite 后端（原 P1）**

memory 后端重启即失，个人"重开窗口还想接着聊"做不到。`budget.py` 新增
`SqliteStore` / `SqliteBudget`（标准库 sqlite3，无新依赖），与 `MemoryStore`/`RedisBudget`
接口完全一致，`SESSION_BACKEND` 由二选一扩为三选一：

- `memory`（默认，零依赖，重启丢失）
- `sqlite`（落 `<仓库根>/data/agent_sessions.sqlite3`，可用 `SESSION_SQLITE_PATH` 覆盖）
- `redis`（多实例）

锁仍仅在进程内有效（单机单进程足够），多实例请用 redis —— 已在 README 注明。
`doctor` 增加 SQLite 读写探针。`config.py` 同步放开 `sqlite` 取值。

**验证**

```
新增 test_sqlite_budget.py          5 项（跨实例持久化/共享计数/锁冲突/clear/非法值）
Agent  pytest                       112 passed, 1 skipped（原 107 → +5）
RAG    pytest                       132 passed
真实 MCP 集成                        PASSED
联调 Demo 离线                      9/9
doctor --full（切 sqlite 后端）      全部就绪，SQLite 可读写
跨进程实测                          进程1 写历史 -> 新进程仍能读回 ✅
ruff format/check                   96 files / All checks passed
```

**文档**：根 README 增「故障排查」表（含错误码对照）与「会话持久化」小节；
`.env.example` 补 `SESSION_SQLITE_PATH` 与三后端说明。

---

### 2026-10-30 · A9 OpenAI 兼容接口与内置 Web UI

**接口**（新增 `openai_compat.py`，随 `py-modules` 打包；`errors.py` 抽出共享错误分类）

- `GET /v1/models`：模型列表（多数 OpenAI 前端启动时会拉取）。
- `POST /v1/chat/completions`：支持 `stream`（SSE，OpenAI chunk 格式 + `data: [DONE]`）。
  - 会话 id 取 `user` 字段 → `X-Session-Id` 头 → 新建。
  - ReAct 推理以 `reasoning_content` 下发；RAG 引用放自定义字段 `react_agent`
    （`citations`/`run_id`/`status`），流式结束附 `elapsed_ms`。
  - `usage` token 暂为 0：`llm_token_usage` 目前只走 `log_event`，不经过 `on_event` 回调，
    无法从事件流取（后续如需成本面板，需把 usage 回流到 emit）。
- `GET /ui`：内置聊天页，HTML 内嵌为字符串常量（随包分发，零额外静态文件），
  含推理过程展示、引用展示、`localStorage` 会话保持、"新建会话"。
- `api.py` 移除重复的 `_classify_error`，统一 `from errors import classify_error`（避免循环导入）。

**修复的真实 bug**：`_stream_agent` 最初写成 `async def` + 内部 `generate()` 返回，
传给 `StreamingResponse` 的是 coroutine → `TypeError: 'coroutine' object is not iterable`。
改为真正的 async generator（函数体直接 `yield`）。

**验证**（真实端口 + TestClient）

```
GET  /health                 {"status":"ok","mcp":"ready"}
GET  /v1/models              正常返回 deepseek-chat
GET  /ui                     200，完整 HTML
POST /v1/chat/completions    非流式 content 正常；usage 结构完整
     流式                    role -> 推理 -> RAG引用[S1]+run_id -> 内容 -> finish=stop -> [DONE]
Agent pytest                112 passed, 1 skipped
RAG   pytest                132 passed
真实 MCP 集成                PASSED
ruff format/check           98 files / All checks passed
```

**用法**：`uv run react-agent serve` 后浏览器打开 http://127.0.0.1:8000/ui ；
或把 Open WebUI 的 API Base URL 填 `http://127.0.0.1:8000/v1`。

---

### 2026-10-30 · A10 混合检索（Dense + BM25 + RRF）与 top_k 观测

**1. 混合检索落地**（`packages/rag`）

- 新增 `bm25.py`：零新依赖的 BM25。CJK 用 **bigram** 切词（"第三季度" → 第三/三季/季度），
  ASCII 保留单词、编号、金额、百分比（`q3-2025`、`12.5%`）；IDF 取 Lucene 形式
  `ln(1 + (N - df + 0.5)/(df + 0.5))`，保证非负。
- `DenseRetriever.retrieve()` 改为两路召回 + RRF 融合：
  `score = Σ 1/(rrf_k + rank)`，`rrf_k` 取 `RAG_RRF_K`（默认 60）。
  关键词一路无命中时自动退化为纯 Dense，行为与改造前一致。
- **关键契约**：`dense_score` 仍写入真实余弦值，RRF 分只进新字段 `fused_score`，
  原始 BM25 分进 `bm25_score`。原因：证据门控阈值 0.20 是针对语义相似度标定的，
  RRF 量纲约 1/61，直接写入会让门控对所有问题都判"证据不足"。
- 证据门控改为取**全部命中中的最高语义分**（原为固定看 rank 1）：混合检索下
  rank 1 可能是关键词命中但语义较弱的片段，若仍看 rank 1 会误判拒答。
- 开关 `RAG_ENABLE_HYBRID_SEARCH`（默认 true，可回退纯 Dense）。

**2. `retrieve_top_k` 观测结论**

`seed_demo` 里的 `retrieve_top_k=1` 是**死配置**——建索引过程不做检索，该参数从未被读到；
已删除并加注释说明。真正生效的有两处：`run_demo`（显式 1）与服务侧 `RAG_RETRIEVE_TOP_K`（默认 6）。

在 `data/rag` 真实索引上跑 7 条用例 × top_k ∈ {1,2,3,4,6} × hybrid ∈ {off,on}：

| top_k | routes 匹配 | 答案匹配 | gold chunk 名次 |
|---|---|---|---|
| 1 | 7/7 | **4/4** | [1,1,1,1] |
| 2 / 3 / 4 / 6 | 7/7 | 1/4 | [1,1,1,1] |

- **路由完全不受影响**（4 success + 3 abstain 稳定），说明混合检索没有破坏拒答边界。
- 答案匹配在 top_k>1 时掉到 1/4，原因不在检索（gold 始终 rank 1），而在**抽取式生成器
  对每个命中片段各抽一句话拼接**：top_k=6 时合同类问题会输出 3 句 + `[S1][S2][S3]`。
  这正是 Demo 固定 `top_k=1` 的原因，已在 `run_demo` 与 README 注明。
- 关键词类查询的排序收益实测：`违约金比例` 的 gold chunk 名次 dense=3 → **hybrid=1**；
  其余查询两者同为 1（本 Demo 语料短、确定性嵌入对原文重合已足够敏感）。

**3. 测试**

```
新增 tests/test_bm25.py                 6 项（切词/排序/无命中/参数校验/空语料）
新增 test_retrieval.py 混合检索用例      4 项（BM25 提权、dense_score 不被污染、
                                            无关键词时退化、RRF 奖励两路共识）
新增 test_evidence.py 门控用例           2 项（取最高语义分 / 全弱仍拒答）
RAG   pytest                            144 passed
Agent pytest                            112 passed, 1 skipped
真实 MCP 集成 (RAG_INTEGRATION=1)        PASSED（答案事实与引用仍与 cases.json 一致）
ruff format/check                       All checks passed
```

---

### 2026-10-30 · A11 答案生成重做 / rerank / 真实语义嵌入 / 向量缓存

**1. 答案生成：句子级选择（`answer.py`）**

旧实现「每个命中片段取首句拼接」在 `top_k>1` 时会把无关片段也写进答案。改为：

- 片段切句（去 Markdown 标题、列表标记、表格行）；
- 三类可解释信号打分：问题词元覆盖率、候选句子集合内 BM25、时间约束命中；
- 追加句子必须带来 **≥2 个新的问题词元**（边际覆盖），避免把同义重复句拼进来；
  `_MIN_MARGINAL_TOKENS=2` 是因为中文 bigram 会跨词造出"定提"（约定|提前）这类假重合；
- 输出仍是**原文整句 + [Sx]**，否定表述（"未约定…"）天然保留，Verifier 无需改动。

实测（7 条用例）：`top_k=1/3/6` 答案全部 7/7 命中，改造前 `top_k=6` 只有 1/4。

**2. rerank（`rerank.py`）**

RRF 之后按 dense / BM25 / 问题词覆盖 / 时间约束四路信号线性重排（默认只重排前 20 条）。
不引入 cross-encoder（torch 数百 MB）与 LLM 打分（每次查询多一次网络往返），
权重可解释、结果可复现；`dense_score` 仍是真实余弦，不参与改写。

**3. 真实语义嵌入（Ollama qwen3-embedding:0.6b）**

用本机 Ollama 实测（8 片段，3 条改写查询）：

| 嵌入 | 命中 | 说明 |
|---|---|---|
| 确定性字符 n-gram | **1/3** | "甲方提前解约要不要担责"检索不到"违约责任"段 |
| qwen3-embedding:0.6b | **3/3** | dense 0.59–0.74，远高于门控阈值 0.20 |

同批修复的工程问题：

- `Settings.env_file` 原来只写 `".env"`（相对 CWD），从 `packages/rag` 运行时读不到仓库根
  配置 → 改为 `(仓库根 .env, 当前目录 .env)`，否则会静默落回默认 provider。
- Ollama 客户端超时 30s 硬编码，而首次载入模型约 85s → 改为可配置（≥60s，默认 120）。
- 访问本机地址时 `urlopen` 会走 `HTTP_PROXY` → 502 Bad Gateway；本机请求改为绕过代理。
- 远端嵌入失败时的确定性降级现在会**打印告警**，不再静默换掉向量空间。

**4. 向量缓存（替代向量数据库）**

实测瓶颈不是"没有向量索引"：1k/5k/20k 片段的首查耗时 0.5s/2.7s/9.8s，其中 **读表 + JSON
解析 embedding 占 90%+**，余弦本身只有 0.045s/1k。因此按索引版本缓存 float32 矩阵 + 预建
BM25 索引（LRU，默认 2 个版本、上限 5 万片段）：

| 片段数 | 改造前 | 缓存后（热） | 提升 |
|---|---|---|---|
| 1k | 521ms | 27ms | 19× |
| 5k | 3122ms | 55ms | 57× |
| 20k | 11876ms | 127ms | 94× |

结论：当前规模（万级片段、单进程）**不需要 Chroma**；引入它会多一份数据源、需要与
index_version 生命周期同步，而瓶颈已被 30 行缓存解决。触发条件（>10 万片段需要 ANN、
多进程并发写、或需要元数据过滤）再考虑。

**5. 可切换性（本轮的配置化）**

- 四种嵌入预设：`ollama`(0.6b 1024 / 4b 2560)、`openai-compatible`、`deterministic`(384)；
  代码默认 `deterministic`（离线可跑），工程默认由 `.env` 指定为 Ollama 0.6b。
- 新增 `react-agent reindex [--kb N]`：换模型后按当前配置重建索引。
- `doctor` 增加嵌入自检：显示 provider/model/维度、探测 Ollama 可达与模型是否存在、
  并对比"当前配置 vs 活跃索引"，不一致时 `[WARN]` 提示跑 `reindex`。
- 查询期始终按索引 provenance 建客户端，维度不符直接报错并提示改哪个变量。

**待统一测试**：Ollama 相关端到端（冷启动、`reindex` 到 1024 维、MCP 集成）本轮未执行，
代码已就绪；`data/rag` 现有索引仍是确定性 384 维，`doctor` 会给出 `[WARN]`，需在服务
可用时跑一次 `react-agent reindex`。

#### A11 补记 · 统一测试（真实 Ollama 语义链路）

**测试结果**

```
RAG    pytest                 184 passed（新增 answer/rerank/cache/embedding presets 等）
Agent  pytest                 117 passed, 1 skipped
真实 MCP 集成 (RAG_INTEGRATION=1)   PASSED（3.2s，模型已热）
doctor                        全部就绪；现有索引 = ollama / qwen3-embedding:0.6b / 1024 维
ruff format/check             All checks passed
```

**测试暴露并修掉的两个真问题**

1. **`.env` 污染单测**：工程默认切到 Ollama 后，`conftest` 里的 `Settings(...)` 也读到 Ollama，
   9 个用例因连不上服务而失败。修法：`tests/conftest.py` 增加 autouse fixture，清掉 `RAG_*`
   环境变量并钉住 `deterministic/384`——环境变量优先级高于 `.env`，测试与工程配置就此解耦；
   需要验证其它后端的用例显式传参即可。

2. **语义嵌入让"主题相关≠答到了"漏过门控**：真实向量下 cosine 普遍在 0.4–0.9，
   原先针对字面重合标定的 0.20 阈值不再有区分度，两条本该拒答的用例
   （`contract_notice_address`、`contract_penalty_ratio`）变成了 success，且答案引用了
   不相关的"违约责任"句。数据：

   | 用例 | 期望 | top dense | 最佳句分 | 问题词覆盖 |
   |---|---|---|---|---|
   | finance_revenue | success | 0.894 | 0.859 | 0.688 |
   | contract_termination | success | 0.909 | 0.700 | 0.556 |
   | contract_notice_address | abstain | 0.393 | 0.554 | 0.231 |
   | contract_penalty_ratio | abstain | 0.673 | 0.600 | 0.333 |

   两条修法：
   - **值型问题必须有值**：问题形如"…比例是多少/地址是什么"时，证据里必须出现数字、
     带量词的中文数字、地址要素或百分号，否则 RETRY→拒答。语义分只能说明相关，
     不能说明答到了。
   - **是非问句豁免**："是否约定…金额/期限"问的是"有没有"，"未约定…"本身就是正确答案，
     若不豁免会被误判为缺值（这正是加规则后第一版出现的过拟合，已修正）。
   - 同时把**片段语义分纳入句子选择打分**（权重 0.35/0.25/0.15/0.25 = 覆盖/BM25/约束/语义），
     避免抽样把"字面重叠但语义更弱"的句子当成答案。

   修正后真实语义链路 **7/7**（路由与答案全对），改写查询也通过 MCP 与 CLI 端到端验证：
   `甲方提前解约要不要担责？` → `任一方提前终止合同… [S1]`。

**换模型后的操作**：`uv run react-agent reindex`（本次已把 `data/rag` 三个知识库重建为 1024 维）。

---

### 2026-10-31 · A12 嵌入自动降级 + 评测集扩容

**1. 远端嵌入不可用时自动降级（`RAG_EMBEDDING_FALLBACK`）**

此前远端（Ollama/云端）不可用会直接报错，服务等于挂掉。现在：

- 检索层捕获 `EmbeddingProviderUnavailable`，把**查询与片段一起**用本地确定性向量重算
  （维度取索引记录的维度），保证同一向量空间；排序/RRF/rerank 逻辑复用；
- 降级结果带 `degraded_embedding=True`，写进 retrieval trace 与 MCP `knowledge_search` 返回，
  前端/Agent 能知道"这次是降级作答"；
- 降级矩阵同样按 `index_version` 缓存，第二次查询不再重算；
- `RAG_EMBEDDING_FALLBACK=error` 可关闭降级（宁可失败也不用降级质量作答）。

顺带修了一个隐性 bug：Ollama 客户端原来把 `URLError` 直接抛出去，降级分支捕获不到；
现在统一归一化为 `EmbeddingProviderUnavailable`（维度/形状错误仍按 `ValueError` 抛出，不降级）。

**2. 评测集 7 → 26 条**

- 文档扩容：财务报告新增毛利率/研发/现金流/应收/销售费用/上年度收入/客户集中度/存货周转；
  合同新增首期款项/交付时间/保密期限/仲裁/不可抗力/知识产权/合同期限/进展报告/权利转让/份数。
- 用例新增 19 条（18 条 success + 1 条时间约束拒答），总计 26 条，覆盖两类知识库、指标与条款、
  数字/日期/比例/主体/频率等不同答案形态。
- 新增 `react-agent eval [--filter] [--verbose]`：路由准确率 + 答案准确率双指标。
- 结果：**确定性嵌入 26/26，Ollama qwen3-embedding 26/26**（路由与答案全对）。

**3. 门控阈值必须按嵌入后端自适应**

扩用例时暴露：4 条新问题的确定性余弦只有 0.08–0.16，被 0.20 阈值误判为"证据不足"。
根因是两种向量空间量级不同（n-gram 0.05–0.5 / 语义 0.4–0.9），一个绝对值不可能同时成立。

- 改为 `evidence_min_score=None` 时按后端取默认：**确定性 0.12 / 语义 0.20**；
- 0.12 是量出来的：库外问题（质保期/培训/付款方式）在 n-gram 下最高 0.112，正好卡在下方；
- 同时把"值型问题必须有值"的判据从"全部命中"收窄到"**最相关的那条**"——否则新加一条带金额
  的条款会让所有值型拒答失效（实测确实如此）。

**已知限制**（记在案）：确定性嵌入下，短句语料仍有个别库外是非问句会蒙对（如"是否约定了质保期"），
这是 n-gram 无法区分近义/无关的固有缺陷；语义嵌入路径不受此影响。

**4. 一个运维坑**：`react-agent reindex` 只会按**已存储的文档内容**重建索引。
改过 `demo/documents/*.md` 后必须重新 seed（删除 `data/rag` 后跑一次 `seed_demo`），
否则新增章节不会进索引——本次已重建为 9 + 13 个片段（1024 维语义索引）。

---

### 2026-10-31 · A13 修复三处已知缺陷

**1. 门控分数改看 rank-1（修库外问题误答）**

早期门控取"全部命中里的最高语义分"，会被语料中某条无关但字面重合的片段抬高：
实测"合同是否约定了质保期？"Top-1 只有 0.112，但别的片段有 0.15 → 蒙过门控。
改为只看**即将交给生成的第一条证据**（rerank 之后的 rank 1）。确定性路径下 6 条库外问题全部拒答。

**2. 新增分差门槛（修语义路径的"都沾边但都不对题"）**

语义嵌入下 cosine 普遍 0.4–0.9，绝对阈值挡不住"主题相关但没答到"。量出来的数据：

| 类别 | Top-1 | Top1−其余均值 |
|---|---|---|
| 库外问题（6 条） | 0.37–0.56 | **0.02–0.12** |
| 正常用例（26 条中最低 6 条） | 0.62–0.80 | **0.17–0.39** |

于是加第二道门槛：`Top1 − mean(其余) ≥ min_margin`，按后端自适应（确定性 0.06 / 语义 0.14）。
两条门槛叠加后：确定性 **26/26 + 6 条库外全部拒答**，语义 **26/26 + 6 条库外全部拒答**。

**3. 生成器拒答不再被当成 success**

`ExtractiveAnswerClient` 找不到能回答的整句时输出"证据不足。"。早期这条会进入 Verifier
（abstain 句豁免校验）→ PASS → 路由 success，但答案其实是拒答；前端会误以为答出来了。
现在 generation 节点识别该哨兵值后短路到 finalize，并写入一条 RETRY 决策，
路由为 `abstain`、`answer` 为 None。

**4. `seed_demo --rebuild` 同步磁盘内容（修运维坑）**

`reindex` / `--rebuild` 只按**已存储的文档**重建，改过 `demo/documents/*.md` 后的新章节永远
进不了索引（本次扩评测集时踩到）。现在重建前会比对文件哈希，内容变化时重新上传旧文档（置 FAILED）
并重建索引；新增回归测试 `test_rebuild_picks_up_edited_demo_documents`。

**验证**

```
RAG    pytest        213 passed（新增 gate 分差 4 项、生成器拒答 1 项、rebuild 同步 1 项）
Agent  pytest        117 passed, 1 skipped
真实 MCP 集成         PASSED
react-agent eval     26/26（确定性）· 26/26（Ollama 语义）
doctor               全部就绪，索引与配置一致
ruff                 All checks passed
```

---

### 2026-10-31 · A14 答案多句合成 + 增量索引

**1. 多句合成：按并列要素各取一句（`answer.py`）**

早期只能"每片段取一句 + 边际词元去重"，遇到"A 和 B 分别是多少"时可能两句都在讲 A。
现在先做要素切分：

- `split_aspects()` 按 `以及/和/与/及/、` 切分，要求连接词两侧都 ≥2 字（避免"参与""和尚"误切），
  最多 3 个要素，并剥掉"分别是多少"这类疑问尾巴；
- 逐要素各取**最相关的一整句**（同一句只出现一次，近似重复句会被去重），按要素顺序输出；
- 取不满 2 句（例如两个诉求正好落在同一句里）时退回原来的贪心选择，不会硬凑。

实测（真实索引）：

```
2025年第三季度毛利率和研发费用分别是多少？
  -> 2025年第三季度毛利率为35%。 [S1] ⏎ 2025年第三季度研发费用为8万元。 [S2]
应收账款余额和销售费用分别是多少？
  -> 截至2025年9月30日，公司应收账款余额为30万元。 [S1] ⏎ 2025年第三季度销售费用为12万元。 [S2]
首期款项金额和交付时间分别是什么？
  -> 甲方应在合同签署后五个工作日内支付首期款项人民币50万元。 [S1] ⏎ 乙方应在2026年3月31日前完成交付。 [S2]
```

注意引用编号随排序而变（确定性嵌入下可能是 `[S2] ⏎ [S1]`），因此回归测试断言"两条事实都在、
各带一个引用"，不写死编号。

**2. 增量索引（`ingestion.py`）**

原来每次重建都把全库重新算一遍向量；文档一多，`ingest`/`reindex` 就是分钟级。

- 重建前读取当前活跃索引的块，建立 `文本哈希 -> 向量` 映射；
- **只有向量空间一致时才复用**：比较 `backend / model / base_url / dimensions / algorithm`
  与当前配置（`_expected_provenance`），不一致就全量重算，绝不混向量空间；
- 只为新增/改动的块调用嵌入服务；索引配置里记录 `reused_chunks` / `embedded_chunks` 便于观察；
- 全部复用时不再创建嵌入客户端（避免一次多余调用，也让离线场景可用）。

实测：`data/rag` 22 个片段全部复用，`reindex` **1.9s**、嵌入调用 0 次。
测试覆盖：二次构建 0 次嵌入、新增文档只算新块、切换模型强制全量重算。

**验证**

```
RAG    pytest        221 passed（新增增量索引 4 项、多句合成 4 项）
Agent  pytest        117 passed, 1 skipped
真实 MCP 集成         PASSED
react-agent eval     26/26（Ollama 语义）；确定性路径 26/26 且不回归
ruff                 All checks passed
```

---

### 2026-10-31 · A15 产品级收口：多轮对话、评测体系、向量空间门控、运行指标

**1. 多轮对话此前是坏的（产品级阻断缺陷）**

`HistoryManager.load()` 在会话已有历史时**直接返回旧历史**，本轮 `task` 从未被追加。
实测（注入假 LLM 观察 messages）：

```text
轮1: ['第一个问题：营业收入是多少']
轮2: ['第一个问题：营业收入是多少', 'Thought: ...Final Answer: ok']   # 本轮问题不见了
```

后果：Web UI 里问第二个问题，模型只看得到上一轮问答然后"接着聊"，答案与本轮提问无关，
且日志无任何异常。现在每轮 `load()` 都会把当前问题追加并立即落盘（即使本轮推理失败也不丢），
多轮 messages 依次为 `[Q1, A1, Q2, A2, Q3]`，每轮只追加一次。

配套：提示词新增"追问改写"规则——省略式/含指代的追问（"那净利润呢""这个条款呢"）先补全成
独立、含主体与时间的问题再调 `knowledge_search`。真实端到端验证：

```text
[轮1] 2025年第三季度营业收入是多少？ -> 2025年第三季度营业收入为100万元，净利润为20万元。 [S1]
[轮2] 那净利润呢？                  -> 2025年第三季度净利润为20万元。 [S1]
```

**2. 评测体系：32 条用例 + 事实集合判分 + 三项指标**

- 新增 6 条并列多诉求用例（毛利率+研发、应收+销售费用、现金流+存货、首付+交付、
  保密期+合同期、仲裁+知识产权），用例支持 `min_top_k` 字段声明前提。
- 判分下沉到 `evidence_reflective_rag/scoring.py`（eval 与 demo 回归共用）：
  按**事实集合**比较，行序与引用编号允许变化，但每条事实必须一字不差且各带一个引用。
  早期写死字符串相等，会让"引用编号随排序变化"变成假失败。
- `react-agent eval` 输出路由/答案/引用三项指标 + 可答/拒答分类，新增 `--json` 便于 CI 比对。

**3. 门控阈值必须跟着"实际使用的向量空间"走**

扩用例时发现 3 条成功用例在"配置=ollama、索引=确定性"场景下被误拒答。根因有两层：

1. 阈值取的是**当前配置**的 provider（0.20），而检索按**索引 provenance** 走确定性向量（0.14）；
2. `rerank()` 重建了 `RetrievalResult`，把 `degraded_embedding` / `embedding_backend` 静默丢掉，
   降级标记在融合/重排链路上一再消失。

修法：`RetrievalResult` 增加 `embedding_backend`（来自索引 provenance），graph 用
`container.evidence_gate_for(backend)` 选阈值；`rerank` 改为 `model_copy(update={"hits": ...})`
只换顺序、保留元信息；多轮融合按"任一轮降级即整体降级"聚合标记。
同时并列诉求问题**豁免分差门槛**——多诉求本就需要多个片段同时相关，分数天然接近
（实测 0.409/0.408/0.408），按"谁一枝独秀"判会误拒答。

修正后：配置/索引不一致场景 **32/32**，降级场景 **32/32**。

**4. 运行指标 `/metrics`**

新增 `metrics.py`：进程内、有界内存（每路由最近 500 个延迟样本）、线程安全。
中间件记录路由/状态码/耗时，错误分类处记录 `error_kinds`，`/metrics` 自身不计数。

```json
{"uptime_seconds": 3.4, "requests_total": 2, "in_flight": 0,
 "requests": [{"route": "/invoke", "class": "2xx", "status": 200, "count": 1}],
 "latency_ms": {"/invoke": {"p50": 1566.5, "p95": 1566.5, "max": 1566.5, "samples": 1}},
 "config": {"mcp": "ready", "session_backend": "memory", "max_concurrent_runs": 10}}
```

错误种类做了归一化（剥掉括号里的 HTTP 码/URL），避免指标基数随输入膨胀。

**5. 过程中修掉的自造缺陷**

- 插入中间件时把 `@app.get("/health")` 贴到了中间件函数上，`/health` 变成 422（被 `/metrics` 实测抓到）；
- `eval` 正常路径的 result dict 没有 `status` 键，非 JSON 输出分支 `KeyError`；
- `cat >>` 重复追加导致 `test_evidence.py` / `test_rerank.py` 出现同名测试（F811），已去重。

**验证**

```text
RAG    pytest                 243 passed（+16：scoring 11、门控/rerank 4、判分相关 1）
Agent  pytest                 130 passed, 1 skipped（+9：多轮 4、指标 9，含重构）
真实 MCP 集成 (RAG_INTEGRATION=1)  PASSED
react-agent eval              32/32（Ollama 语义）· 32/32（确定性）
真实多轮端到端                轮1 营收 100 万 → 轮2 "那净利润呢" → 净利润 20 万 [S1]
ruff format/check             All checks passed
```

---

### 2026-10-31 · A16 用量与成本回流到事件流

**背景**：`llm_token_usage` 此前只写日志（`log_event`），不进 `on_event` 回调，导致
OpenAI 接口的 `usage` 恒为 0、`/metrics` 没有成本概念、"这次问答花了多少钱"完全不可见。

**为什么不改 `call_llm` 的返回类型**：它的契约是"返回回答字符串"，
`context.py` 的压缩、所有测试、可注入的 `llm_call` 都依赖它。改成返回元组要动一大片，
风险远大于收益。改用 **contextvars**：`call_llm` 拿到网关的 `usage` 就 `record_usage(...)`，
不知道谁在跑；`run_agent` 用 `meter_run()` 开计量器。协程上下文天然隔离，并发请求各记各的账。

**改动**

| 位置 | 变化 |
|---|---|
| `usage.py`（新） | `UsageMeter`（tokens/calls/cost/per_call）+ `estimate_cost` + `format_cost` + `meter_run` |
| `agent.py` | `run_agent` 变薄包装（计量 + `finally` 汇总），主循环改名 `_run_agent_inner`；每步 emit `llm_token_usage`（本步增量 + 累计 + 累计成本），结束 emit `usage_summary` 并填 `usage_sink` |
| `api.py` | `/invoke` 响应加 `usage`；SSE `done` 事件加 `usage`；两者都记入 `/metrics` |
| `openai_compat.py` | 非流式 `usage` 用真实值 + `react_agent.cost_cny`；流式末个 chunk 带 `usage`（`stream_options.include_usage` 约定） |
| `metrics.py` | 新增 `note_usage`，快照加 `usage`（runs / tokens / cost） |
| `react_agent_cli.py` | `ask` 打印用量与成本；`doctor` 显示单价与"典型一问"估算 |

`usage_sink` 用**就地填充**而不是改返回值：`run_agent` 的签名对既有调用方保持兼容
（测试零改动即通过），也覆盖了失败路径——`finally` 里汇总，失败请求同样烧了 token。

**实测**

```text
POST /invoke
  usage: {"prompt_tokens": 1565, "completion_tokens": 119, "total_tokens": 1684,
          "calls": 2, "cost_cny": 0.004082, "cost_display": "¥0.004082", "duration_ms": 5342.8}
GET /metrics
  usage: {"runs": 1, "prompt_tokens": 1565, "completion_tokens": 119,
          "total_tokens": 1684, "cost_cny": 0.004082}
POST /v1/chat/completions (stream=true)
  末个 chunk: usage {"prompt_tokens":1576,"completion_tokens":117,"total_tokens":1693}
              react_agent {"elapsed_ms":2352,"cost_cny":0.004088,"calls":2}
doctor
  单价 2.0 / 8.0 元每百万 tokens（输入/输出）；典型一问约 0.006400 元
```

**单价是估算**：默认取 deepseek-chat 标准价（2 / 8 元每百万），会随官方调价过时，
已在 `.env.example` 与 README 注明可按 `LLM_PRICE_*_PER_MTOK` 覆盖。

**测试**（`tests/test_usage.py`，16 项）

```text
计量与成本        累加 / 忽略空 usage / 单价可配 / 非法单价回退 / 小额成本展示
并发隔离          asyncio.gather 两个任务各记各的账（先各 100/999，交错再记一次）
嵌套与无计量器    meter_run 可嵌套并恢复；没有计量器时 record_usage 静默忽略
run_agent 汇总    填 sink、emit llm_token_usage + usage_summary、失败路径仍上报
接口契约          /invoke 与 /stream 的 done 事件带 usage；_openai_usage 形状标准
metrics 累计      多次 run 累加；与单次 usage 口径一致
```

**验证**：RAG 243 passed、Agent **146** passed/1 skipped、真实 MCP 集成 PASSED、ruff 全过。

---

### 2026-10-31 · A17 知识库管理 CLI + 长会话摘要

**1. 「长会话摘要」修的是两个真缺陷**

**(a) 压缩参数传反了（只在长会话触发，最隐蔽）**

`HistoryManager` 调 `compress_conversation(history, llm, self.task, build_system_prompt(), ...)`，
而函数签名是 `(messages, llm_call, system_msg, initial_task, ...)`——因此压缩后：

```text
[system: "2025年第三季度营业收入是多少"]      <- 任务被当成系统提示词
[user:   "<整段 ReAct 系统提示词>"]           <- 系统提示词降级成用户消息
[assistant: Summary of earlier conversation]
[最近 N 条]
```

模型不再受系统提示约束（它成了普通用户内容），而 system 只剩一句任务。日志里没有任何异常。
修法：参数全部改为**关键字传**（`system_msg=` / `keep_recent=`），`initial_task` 由内部取
第一条 user 消息推导，签名上就不可能再传错。

**(b) 摘要内容不保留结论，窗口还会切断问答**

- 摘要提示词原来是"用户目标 / 已读文件 / 已写文件 / 失败原因 / 未完成"，**没有"已确认的结论"**，
  压缩后模型会忘掉答过的数字，或重复检索同一个问题。现在新增该小节，并要求**保留引用编号
  （如 `[S1]`）与数字原样**。
- `messages[-keep_recent:]` 按条数硬切，会以 assistant（半句结论）或工具 observation 开头。
  现在窗口**向前对齐到用户提问**。
- 摘要落盘时系统提示词原样放回 system 位；摘要长度上限 2000 字符。

**(c) 压缩被反复触发 → 重复付费**

压缩本身是一次 LLM 调用。实测一次 3 步问答触发了 **3 次压缩**（`usage.calls=6`，其中 3 次是摘要），
成本里近一半是重复的摘要费。原因：`save()` 每步都调 `_compress_if_needed`，而压缩后历史
仍可能超限。现在加了**节流**：记录上次压缩后的消息条数，只有增长 ≥2 条才允许再压。

真实长会话验证（把 `CONTEXT_TOKEN_LIMIT` 压到 200 强制触发）：

```text
[轮1] 2025年第三季度营业收入是多少？ -> 2025年第三季度营业收入为100万元，净利润为20万元。 [S1]
[轮2] 那毛利率呢？                 -> 2025年第三季度毛利率为35%。 [S1]
[轮3] 再告诉我研发费用。            -> 2025年第三季度研发费用为 8 万元。[S1]
context_compressed: condensed=3 kept=3 summary_chars=931
```

**2. 知识库管理 CLI**

```text
react-agent kb list              # 名称 / 别名 / 文档数 / 活跃片段 / 向量空间
react-agent kb info <name>       # 文档明细 + 索引版本（* = 活跃）
react-agent kb delete <name> [--yes]
```

- `Repository.delete_knowledge_base()`：DB 靠外键级联（文档/片段/索引版本/问答/失败报告），
  返回删除统计与"删除后不再被引用的 sha256"。
- **对象文件只删孤儿**：`objects/<sha256>` 是内容寻址的，两个库导入同一份内容时共享，
  删一个不能动那份文件（有专门的回归测试）。
- **清单同步**：删除后移除 `runtime_manifest.json` 里的条目，否则 `eval` 与联调 Demo 会找已删的库。
- **不加 `--yes` 只预览**并返回非 0，符合破坏性操作的默认安全姿势。
- CLI 里新增 `_open_rag_container()`：`ingest` 之前手写 `Settings(embedding_provider=os.getenv(...))`，
  与 serve 是两套配置，可能把新文档建到不同向量空间；现在统一走 `Settings(data_dir=...)`。
- 表格按**显示宽度**补空格（CJK 占 2 列），否则中文库名会错位。
- `CHUNKS` 用**活跃索引**片段数；`kb info` 另给"含历史版本共 N"——早期两者混用会显示 26 而实际检索 13。

顺带：降级检索现在会把**原因**写进 stderr（`backend@base_url` + 异常，按来源去重）。
之前只标记 `degraded_embedding=True`，排查时不知道是服务没起、超时还是模型缺失。

**验证**

```text
RAG    pytest                 248 passed（+5：统计口径 / 级联 / 孤儿对象 / 不存在 / 不越界）
Agent  pytest                 160 passed, 1 skipped（+14：压缩结构/引用/窗口/节流、kb list/info/delete）
真实 MCP 集成                 PASSED
长会话真实链路                3/3 轮答对，压缩事件含 condensed/kept/summary_chars
kb 删除实测                   预览拦截 → 确认删除 → 对象 2→1、清单条目移除
ruff format/check             All checks passed
```

---

### 2026-11-01 · A18 答案的事实级校验（属性-数值绑定）

**问题**：原 `NumericConsistencyVerifier` 只查"数字是否出现在引用片段里"，于是两类错误必然漏过：

```text
证据：2025年第三季度毛利率为35%。2025年第三季度研发费用为8万元。
答案：2025年第三季度毛利率为8万元。 [S1]        <- 旧实现判 PASS（张冠李戴）
答案：保密义务在合同终止后继续有效五年。 [S1]     <- 中文数字完全不在检查范围
```

**做法**（新增 `factcheck.py`）：

1. **两侧都做属性-数值配对**：答案抽出 `[("毛利率","35%"), ...]`，引用片段也抽出
   `[("毛利率","35%"), ("研发费用","8万")]`，再按属性对齐比较。
   先按"句子"取值是错的——"营收为 100 万元，成本为 60 万元"里把营收写成 60 万元会漏过。
2. **中文数字归一化**：只在中文数字紧跟量词时转换（`三年`→`3年`、`三十日`→`30日`、
   `一百二十万元`→`120万元`），`一般/一致/万一` 保持原样。
3. **空格与千分位**：LLM 常输出 `120 万元`，数字与单位间的空格必须合并，否则单位被切掉、
   数值退化成裸的 `120`；`1,000元` 的千分位不能用 `\b` 删（中文字符也是 word 字符，
   不存在词边界），改成"后面恰好三位数字且不再是数字"。
4. **单位等价**：`100万元` ≡ `100万`，但 `8元` ≠ `8万元`（不允许单位缺失）。
5. **宁可漏报不可误报**：属性词抽不准或引用里没有同一属性词时**退回存在性检查**（等价旧行为），
   绝不因为解析失败把正确答案判成失败——已用 32 条用例验证无误报。

**验证**

```text
新测试 tests/test_factcheck.py    28 项（归一化 10、抽取 5、一致性 13）
verifier 集成测试                  +3（张冠李戴 / 正确数字仍通过 / 中文数字错）
RAG    pytest                     279 passed（原 248）
Agent  pytest                     160 passed, 1 skipped
react-agent eval（确定性）         32/32，无一例因新校验被误判
ruff                              All checks passed
```

顺带修了 `eval` 的展示：确定性后端原来显示 `qwen3-embedding:0.6b`，会让人以为在用语义检索，
现在显示 `char-ngram`。

---

### 2026-11-01 · A19 多跳分解：跨片段比较

**目标**：「哪个季度毛利率最高」这类问题需要**在多个片段间比较取值**，而抽取式生成器只会
"挑最相关的一句"——可能碰巧答对，也可能把某个季度的数字说成"最高"，且无法解释依据。

**做法**（新增 `comparison.py`，确定性、可解释，不引入 LLM 分解）

1. 识别比较意图：必须同时出现「哪个/哪一」+「最高/最低/最大/最小」这类词。
   "最高值是多少"只是普通取值问题，不会误触发。
2. 比较类问题自动加深候选（`RAG_COMPARISON_TOP_K=12`），且深度**同时**作用于检索与融合——
   只放大检索、融合时又按 `retrieve_top_k` 截断的话等于没放大（实测只剩 1 条，比较直接失效）。
3. 在候选片段上抽「属性 ↔ 数值」对（复用 `factcheck.extract_facts`），只保留属性出现在问题里的；
   按单位分组（百分号与金额不可混比，万元/亿元折算后可比）。
4. 组内取极值，答案取**该值所在的原文整句** + `[Sx]`；比较依据写进 trace：
   `compared 4 candidates on percent: 35%(S2)、32%(S4)、31%(S1)、29%(S3)`。
5. 可比取值少于 2 个 → **直接拒答**，不退回"挑最相关的一句"（那会把单点数字说成"最高"）。

**两处门槛联动**（都是实测出来的）

| 现象 | 原因 | 处理 |
|---|---|---|
| 四个季度全被判"证据不足" | 分差门槛要求 top-1 一枝独秀，而比较场景四个片段同等相关（分差 0.04） | 比较类问题**豁免分差门槛** |
| 仍是 abstain | 问题含"哪个/最高"这类泛化词，与具体句子的重合天然偏低；再叠加 Agent 的多问句改写后，top-1 分数跌破普通门槛 | 比较类问题用**更低门槛**（确定性 0.08 / 语义 0.15） |

放宽分数门槛是安全的：比较器凑不齐两个可比取值就不会作答，库外问题蒙不过去。

**数据与用例**：新增第三份演示文档 `quarterly_metrics.md`（四个季度各一段，切成 4 个独立 chunk，
真正的跨片段），`cases.json` 加 4 条用例（最高/最低/营收最高/普通取值对照），共 **36 条**。

**Agent 侧修的一个真问题**：模型把「哪个季度毛利率最高」改写成
「哪个季度的毛利率最高？各季度毛利率分别是多少？」（两个问句拼接），检索分数被拉低 → abstain。
提示词补规则：比较类问题**原样检索**，不要改写、不要拼多问句；跨片段比较由检索服务完成。

**真实端到端**（Agent → MCP → RAG，确定性嵌入）

```text
哪个季度毛利率最高？ -> 2025年第三季度毛利率最高，为35%。[S2]
哪个季度毛利率最低？ -> 2025年第一季度毛利率最低，为29%。[S2]
哪个季度营业收入最高？ -> 2025年第三季度营业收入最高，为100万元。[S4]
```

**验证**

```text
新增 tests/test_comparison.py   16 项（识别/极值/单位折算/不混比/不足两项/答案整句）
RAG    pytest                   299 passed（原 279）
Agent  pytest                   160 passed, 1 skipped
真实 MCP 集成                   PASSED
react-agent eval（确定性）       36/36（含 4 条多跳用例）
ruff                            All checks passed
```
