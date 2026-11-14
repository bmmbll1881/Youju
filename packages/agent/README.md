# 问答服务

ReAct 主循环 + 工具白名单 + 会话预算。它把知识库引擎当成一个 MCP 工具使用，
并在非 `success` 状态下由**代码**注入 `[系统约束]`，禁止用常识补齐证据缺口。

工具注册表除 `knowledge_search` 外还有 `read_file` / `write_file`：它们是 workspace 沙箱内的
可选文件能力，处理用户临时材料，读到的内容**不得当作知识库证据**，也不计入 48 条主评测。
主价值链路只走 `knowledge_search`（见 [当前设计约束 C20](../../docs/design/constraints.md)）。

源码采用 uv 风格的 src 布局（`src/text_react_agent/`），与 `packages/rag` 一致：包内模块统一用
`from text_react_agent.xxx import ...` 引用；`demo/` / `evaluation/` / `tests/` 位于包根，
由 `pyproject.toml` 的 `pythonpath = ["src", "."]` 解析。

本文件只写**本包的边界与单独运行方式**。安装、配置、接口与部署约束见：
[仓库根 README](../../README.md)、[使用说明](../../docs/usage.md)、
[系统设计](../../docs/design/architecture.md)、[测试与评测](../../docs/testing.md)。

## 目录

```text
packages/agent/
├── src/text_react_agent/
│   ├── agent.py                 # 主循环、LLM 调用、协议解析与事件
│   ├── tools.py                 # 工具注册表（本地工具 + MCP 工具契约，提示词由它生成）
│   ├── tool_dispatch.py         # 同步/异步工具分派、observation 序列化与收缩
│   ├── knowledge_backend.py     # 知识库后端（Mcp / Stub / Null）
│   ├── mcp_client.py            # MCP stdio 客户端（会话复用）
│   ├── parser.py  prompts.py    # ReAct 协议解析、系统提示词
│   ├── api.py  openai_compat.py # FastAPI + SSE、OpenAI 兼容接口与内置 /ui
│   ├── budget.py                # 会话预算、历史与锁（memory / sqlite / redis）
│   ├── context.py               # 长会话压缩（结构化摘要 + 引用保留 + 节流）
│   ├── usage.py  metrics.py     # token 计量与成本、进程内运行指标
│   ├── errors.py  logger.py     # 异常分层 / 稳定错误码、结构化事件日志与 trace_id
│   ├── cache.py  security.py    # 线程安全 TTL LRU、鉴权 / 令牌桶 / 请求体上限 / CORS
│   ├── evaluation.py            # 评测引擎：套件/指标/汇总/回归对比（可注入执行器）
│   ├── memory.py                # 长期记忆：写入/检索/更新/过期清理，会话与任务维度隔离
│   ├── config.py                # 类型化配置、路径推导与环境变量单一入口
│   └── react_agent_cli.py       # react-agent：serve / ask / ingest / kb / reindex / eval / doctor
├── demo/                        # 离线演示、MCP 联调 Demo、内存预算
├── evaluation/                  # 任务集与评测器（确定性 / 在线 / 压测）
└── tests/                       # 11 个按域组织的测试文件（含治理专项与新增模块用例）
```

## 单独运行

依赖由仓库根的 uv workspace 统一管理，在仓库根执行一次 `uv sync` 即可。

```powershell
cd packages/agent

# 走 Agent 主循环的离线演示（ScriptedLLM，零外部依赖）
uv run python -m demo.run_demo

# MCP 联调：A 段链路自检不依赖 LLM，B 段端到端任务需要 DEEPSEEK_API_KEY
uv run python -m demo.run_integrated_demo
uv run python -m demo.run_integrated_demo --offline   # 只跑链路自检

# 测试（149 项通过；覆盖率 72%）
uv run pytest -q
$env:RAG_INTEGRATION='1'; uv run pytest -q -k real_mcp   # 真实 MCP 子进程集成
uv run pytest --cov=src/text_react_agent --cov-report=term-missing
```

默认跳过的 1 条需要 `RAG_INTEGRATION=1`，它会真正拉起知识库引擎子进程，并读取两端共享的
`demo/cases.json`；缺文件时 `skip` 而不是失败。

服务启动：

```powershell
cd <仓库根>
uv run react-agent serve      # 自动 seed 演示库 + 起服务（单 worker，MCP 子进程生命周期要求）
```

## 本包的三条硬约束

1. **单进程**：`--workers` 必须为 1，每进程在 lifespan 拉起一个 MCP 子进程；
2. **约束下沉为代码**：非 `success` 状态由 `tool_dispatch` 追加 `[系统约束]`，不靠提示词约定；
3. **observation 必为合法 JSON**：`MAX_OBSERVATION_CHARS` 超限时逐级收缩（先裁证据条数，
   再裁 answer，最后只留标量），保证写进历史的内容始终可解析。

其余部署约束（SQLite 单写者、会话锁、并发上限）见
[使用说明 §9](../../docs/usage.md#9-并发与部署约束)。

## 评测

```powershell
uv run python -m evaluation.eval_runner --fail-under 0.8                      # 离线 smoke
uv run python -m evaluation.eval_runner --deterministic-agent `
  --tasks-file evaluation/deterministic_tasks.json                            # 确定性 Agent 场景
uv run python -m evaluation.eval_runner --online `
  --tasks-file evaluation/online_tasks.json                                   # 真实 LLM
uv run python -m evaluation.redis_acceptance --instances 4 --operations 250    # Redis 多进程验收
uv run python -m evaluation.load_test --requests 40 --workers 4                # 本地压测（脚本化回复）
```

报告字段与指标口径见 [测试与评测](../../docs/testing.md)。
