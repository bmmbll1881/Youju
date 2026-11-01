# react-rag-agent

**Text ReAct Agent + Evidence Reflective RAG**，单一仓库（uv workspace）。
Agent 通过 stdio MCP 把可追溯 RAG 当作一个工具使用；答案只采用带 `[S1]` 引用、
且通过校验的抽取式结果，拒答时说明缺什么。比较、两跳、区间比较由确定性执行器完成，
不把取数与算术交给模型。

> 一句话定位：**可溯源优先**的本地 RAG + ReAct Agent —— 答案能回查原文，
> 算出来的数字能重算复现，答不出时说清缺什么。

## 亮点

| 亮点 | 做法 |
|---|---|
| 派生数值只能重算 | 差值与百分比不在原文里，校验时从引用片段重新取两值重算，不做字面匹配 |
| 确定性推理层 | 比较 / 两跳 / 区间 / 排名都是确定性执行器；模型只做分类与改写，不参与取数 |
| 拒答原因贯通 | 失败原因从门控一路带到用户（`detail` 而非"证据不足"），并进 `/metrics` |
| 生成与校验成对设计 | 引用格式 → 引用支撑 → 事实级数字（属性-数值绑定）三道确定性校验 |
| 评测与回归共用判据 | 同一套 `scoring` 判"答案对不对"，48 条用例覆盖四条执行路径与拒答 |

四条执行路径：

```text
取值型   2025年第三季度营业收入是多少？        → 检索 + 抽取式生成
比较型   哪个季度毛利率最高？                  → 跨片段比较（结论 + 候选明细）
链式     毛利率最高的季度，营业收入是多少？    → 两跳（先定实体，再取属性）
算术型   第三季度比第二季度增长多少？          → 区间比较（差值 + 百分比，可重算）
```

## 目录结构

```text
react-rag-agent/
├── README.md                 # 本文件：项目门面与导航
├── CHANGELOG.md              # 版本变更（面向使用者）
├── docs/                     # 文档体系（索引见 docs/README.md）
│   ├── requirements.md       # 需求说明：目标、范围、验收指标
│   ├── design/               # 架构、答案契约、技术决策（ADR）
│   ├── guides/               # 使用说明、测试与评测
│   └── progress.md           # 阶段记录 A1..A25
├── pyproject.toml            # uv workspace（成员 + 统一 dev 依赖组）
├── uv.lock                   # 唯一锁文件
├── .env.example              # 配置模板（复制为 .env；.env 永不入库）
├── data/                     # 运行时数据（SQLite/索引，自动生成，gitignore）
├── workspace/                # Agent 文件工具的工作区（gitignore）
└── packages/
    ├── agent/                # ReAct Agent（扁平模块）
    │   ├── react_agent_cli.py    # serve / ask / ingest / kb / reindex / eval / doctor
    │   ├── agent.py api.py tools.py tool_dispatch.py mcp_client.py ...
    │   ├── context.py budget.py usage.py metrics.py
    │   └── demo/ evaluation/ tests/
    └── rag/                  # Evidence Reflective RAG（src 布局）
        ├── src/evidence_reflective_rag/   # graph / retrieval / evidence / verifier …
        │                                  # comparison / multihop / delta / entities
        ├── demo/             # 演示语料 + cases.json（两端共用测试数据）
        ├── evaluation/  tests/
```

## 快速开始

需要 Python 3.11+ 与 [uv](https://docs.astral.sh/uv/)。默认嵌入走本机 Ollama
（`qwen3-embedding:0.6b`），启动前让它看到模型目录：`OLLAMA_MODELS=<模型目录> ollama serve`。

```powershell
uv sync                                  # 一次装齐两端运行时 + 测试 + 评测依赖
Copy-Item .env.example .env              # 填 LLM_API_KEY（在线问答需要），其余保持默认
uv run react-agent doctor --full         # 自检：依赖 / LLM / 会话后端 / 知识库 / MCP 握手
uv run react-agent serve                 # 首跑自动 seed 四个演示库
#   -> http://127.0.0.1:8000        健康检查 /health
#   -> http://127.0.0.1:8000/ui     内置聊天页
```

```powershell
# 一次性问答
curl -X POST http://127.0.0.1:8000/invoke -H "Content-Type: application/json" `
  -d '{"task":"根据季度经营数据回答：毛利率最高的那个季度，营业收入是多少？","session_id":"demo-1"}'

# 不起服务
uv run react-agent ask "合同是否约定违约金比例？" --session-id cli-1
```

也提供 OpenAI 兼容接口（`/v1/models`、`/v1/chat/completions`），可接 Open WebUI / Chatbox。
完整说明见 [docs/guides/usage.md](docs/guides/usage.md)。

## 质量基线

```text
uv run react-agent eval            # 48 条端到端用例：路由 / 答案 / 引用 / 原因 四项指标
uv run pytest packages/rag/tests   # 377 项，覆盖率 91%
cd packages/agent; uv run pytest   # 166 通过 / 1 跳过（真实 MCP 集成需 RAG_INTEGRATION=1）
uv run ruff check . && uv run ruff format --check .
```

当前 **48/48**（语义嵌入与确定性嵌入各跑一遍）。评测与服务共用同一个 SQLite 库（单写者），
**跑评测前先停掉 `serve`**。

> **两套测试要分目录跑，不要从仓库根一次跑两个目录**：`demo`、`evaluation` 是包内目录，
> 只有以该包为 rootdir 时才是顶层模块；两套里还有同名文件（`test_serving.py`、
> `test_evaluation.py`）。根目录一次跑会得到 4 个 `ModuleNotFoundError`，
> 那是加载方式问题，不是代码坏了。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/README.md](docs/README.md) | 文档体系索引与维护约定 |
| [docs/requirements.md](docs/requirements.md) | 目标、功能需求、非目标、验收指标、术语表 |
| [docs/roadmap.md](docs/roadmap.md) | 路线图：P0–P7 阶段任务、依赖、约束、验收标准 |
| [docs/design/architecture.md](docs/design/architecture.md) | 分层、流水线、推理层、检索、校验、接口 |
| [docs/design/answer-contract.md](docs/design/answer-contract.md) | 答案格式契约（Verifier 与判分的依据） |
| [docs/design/decisions.md](docs/design/decisions.md) | 技术决策与其代价 |
| [docs/guides/usage.md](docs/guides/usage.md) | 安装、调用、导入、配置、观测、排障 |
| [docs/guides/testing.md](docs/guides/testing.md) | 测试结构、判分口径、加用例、覆盖率 |
| [docs/guides/learning-path.md](docs/guides/learning-path.md) | 学习计划：L0–L6 任务/依赖/约束/产出/验收 |
| [docs/guides/walkthrough-l0-l1.md](docs/guides/walkthrough-l0-l1.md) | L0/L1 逐步指导与验收答案 |
| [docs/progress.md](docs/progress.md) | 阶段记录与当前遗留 |
| [CHANGELOG.md](CHANGELOG.md) | 版本变更 |

包级说明：[packages/agent](packages/agent/README.md) · [packages/rag](packages/rag/README.md)。

## 已知边界

- **单进程**：每进程一个 MCP 子进程、一个 SQLite 连接，`--workers` 必须为 1；
- **无鉴权**：MCP 走本机管道，定位个人/小团队本地部署；
- **序列问句不支持**：「第一到第四季度连续增长吗」明确拒答，不用猜测填充；
- **抽取式生成**：表达不如自由生成流畅，这是可溯源性的成本。

详细限制与取舍见 [docs/progress.md](docs/progress.md#当前遗留) 与
[docs/design/decisions.md](docs/design/decisions.md)。

## 许可证

MIT，见 [LICENSE](LICENSE)。
