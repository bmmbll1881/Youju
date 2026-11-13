# traceable-kb-qa · 可溯源知识库问答

把企业内部文档（财务报告、合同条款、产品线数据）变成**可问答、可核验**的本地知识库。
答案只采用带 `[S1]` 引用、能回查原文的整句；差值与百分比由确定性执行器从引用片段重算得出；
证据不足时明确拒答，并说明缺哪条证据。

> 一句话定位：**可溯源优先**的本地知识库问答系统 —— 答案能回查原文，算出来的数字能重算复现，答不出时说清缺什么。

**输入范围**：知识库导入 UTF-8 纯文本（`.md` / `.markdown` / `.txt` / `.py` / `.json` / `.yml` / `.yaml` / `.example`）以及 PDF、Word（`.docx`）、HTML（`.html` / `.htm`）；后三类在内存中抽成纯文本再索引，不落盘、不改文件名与内容哈希。除问答接口外，还提供 ReAct Agent 工具接入、REST / SSE / OpenAI 兼容接口与内置 Web UI。

## 适用场景

| 用户 | 场景 | 关注点 |
|---|---|---|
| 个人 / 小团队 | 把一批 Markdown 文档变成可问答的本地知识库 | 部署简单、离线可用、答案可信 |
| 集成方 | 把知识库作为 Agent 的一个工具接入 | 稳定返回契约、可回查的 run_id、明确的失败原因 |
| 维护者 | 持续改检索与推理逻辑 | 有回归护栏、失败原因可定位 |

## 能回答什么

| 问句类型 | 例子 | 执行路径 |
|---|---|---|
| 取值 | 2025 年第三季度营业收入是多少？ | 检索 + 抽取式生成 |
| 比较 | 哪个季度毛利率最高？ | 跨片段比较（结论 + 候选明细） |
| 链式 | 毛利率最高的季度，营业收入是多少？ | 两跳（先定实体，再取属性） |
| 算术 | 第三季度比第二季度增长多少？ | 区间比较（差值 + 百分比，可重算） |

## 核心能力

| 能力 | 做法 |
|---|---|
| 答案可回查 | 每条事实断言至少带一个 `[Sx]` 引用；引用支撑与事实级数字均做确定性校验 |
| 派生数值可重算 | 差值与百分比不在原文里，校验时从引用片段重新取两值重算，不做字面匹配 |
| 取数与算术不交给模型 | 比较 / 两跳 / 区间 / 排名都是确定性执行器；模型只做分类与改写 |
| 拒答说明原因 | 失败原因从门控一路带到用户与 `/metrics`，而不是笼统的「证据不足」 |
| 多知识库 | 纯文本 / PDF / Word / HTML 统一建索引、混合检索（Dense + BM25 + RRF），4 个演示库开箱可用 |
| 多种接入 | CLI、REST `/invoke`、SSE `/stream`、OpenAI 兼容 `/v1`、内置 Web UI、MCP 工具 |
| 可观测 | `/metrics` 含路由、延迟、用量、知识库结果分布与失败原因 Top N |

## 快速开始

需要 Python 3.11+ 与 [uv](https://docs.astral.sh/uv/)。默认嵌入走本机 Ollama
（`qwen3-embedding:0.6b`），启动前让它看到模型目录：`OLLAMA_MODELS=<模型目录> ollama serve`。

```powershell
uv sync                                  # 一次装齐两端运行时、测试与评测依赖
Copy-Item .env.example .env              # 填 DEEPSEEK_API_KEY（在线问答需要），其余保持默认
uv run react-agent doctor --full         # 自检：依赖 / LLM / 会话后端 / 知识库 / MCP 握手
uv run react-agent serve                 # 首跑自动 seed 四个演示库
#   -> http://127.0.0.1:8000        健康检查 /health
#   -> http://127.0.0.1:8000/ui     内置聊天页
```

```powershell
# 一次性问答
curl -X POST http://127.0.0.1:8000/invoke -H "Content-Type: application/json" `
  -d '{"task":"根据季度经营数据回答：毛利率最高的那个季度，营业收入是多少？","session_id":"demo-1"}'

# 不起服务，直接问一句
uv run react-agent ask "合同是否约定违约金比例？" --session-id cli-1
```

也提供 OpenAI 兼容接口（`/v1/models`、`/v1/chat/completions`），可接 Open WebUI / Chatbox。
完整说明见 [使用说明](docs/usage.md)。

## 当前状态

| 项目 | 状态 |
|---|---|
| 端到端评测 | **48/48**（语义嵌入与确定性嵌入各跑一遍） |
| 知识库引擎测试 | 389 项通过，覆盖率 92% |
| 问答服务测试 | 170 通过 / 1 跳过（真实 MCP 子进程集成需 `RAG_INTEGRATION=1`） |
| 效果对比 | 见 [docs/overview.md §7](docs/overview.md#7-效果对比消融实验)：检索 47/48→48/48、门控误答 90%→0%、数值错配 18/18 拦截 |
| 静态检查 | `ruff check` + `ruff format --check` 全绿 |
| 部署形态 | 单进程、无鉴权，定位个人 / 小团队本地部署 |

```powershell
uv run react-agent eval            # 48 条端到端用例：路由 / 答案 / 引用 / 原因
uv run pytest packages/rag/tests   # 知识库引擎
cd packages/agent; uv run pytest   # 问答服务
uv run ruff check . && uv run ruff format --check .
```

> 评测与服务共用同一个 SQLite 库（单写者），**跑评测前先停掉 `serve`**。
> 两套测试要分目录跑：`demo`、`evaluation` 是包内目录，且两边有同名测试文件；
> 从仓库根一次跑两个目录会因模块解析方式报错。

### 已知边界

- **单进程**：每进程一个 MCP 子进程、一个 SQLite 连接，`--workers` 必须为 1；
- **无鉴权与多租户**：MCP 走本机管道，定位个人 / 小团队本地部署；
- **序列 / 趋势问句不支持**：「第一到第四季度连续增长吗」明确拒答，不用猜测填充；
- **抽取式生成**：表达不如自由生成流畅，这是可溯源性的成本；
- **导入格式**：UTF-8 纯文本与 PDF / DOCX / HTML；后三类由 pypdf / python-docx / BeautifulSoup 在内存抽成文本，引用回查到该文本，不保留页码与版式，图片不抽取，表格按行转文本。扫描件 / 图片型 PDF 无文本会被拒绝，老版 `.doc` 不支持；HTML 需为 UTF-8 编码。

## 交付结构

```text
traceable-kb-qa/
├── README.md                 # 产品门面
├── docs/                     # 产品文档
│   ├── README.md             # 文档导航
│   ├── overview.md           # 定位、场景、功能与验收状态
│   ├── usage.md              # 安装、调用、配置、观测、排障
│   ├── testing.md            # 测试与评测
│   └── design/               # 系统设计、答案契约、当前设计约束
├── pyproject.toml            # uv workspace（成员 + 统一 dev 依赖组）
├── uv.lock                   # 唯一锁文件
├── .env.example              # 配置模板（.env 永不入库）
├── .github/workflows/ci.yml  # 静态检查 + 两套测试
├── LICENSE
└── packages/
    ├── agent/                          # 问答服务
    │   ├── src/text_react_agent/       # ReAct 主循环、HTTP/SSE/CLI/Web UI
    │   └── demo/ evaluation/ tests/
    └── rag/                            # 知识库引擎
        ├── src/evidence_reflective_rag/  # 检索、门控、确定性推理、校验
        └── demo/ evaluation/ tests/
```

两个包同为 uv 风格的 src 布局：`packages/*/src/<包名>/` 放源码，`demo/` / `evaluation/` /
`tests/` 放在包根，由 `pyproject.toml` 的 `pythonpath = ["src", "."]` 解析。
这三类是开发资产：`demo/` 提供演示语料与联调脚本，`evaluation/` 是手动运行的离线 / 压力评测脚本，
`tests/` 是单测；产品主评测入口只有 `react-agent eval`。

引擎另有一个独立 HTTP app 与 4 个调试类 MCP 工具，ReAct 还有 `read_file` / `write_file`
两个可选文件工具，它们都不在主问答链路上（见
[系统设计 §11](docs/design/architecture.md#11-可选与调试入口不属主链路)）。

运行时目录有三处，都在本地生成、不入库：`data/rag/`（知识库与原始文件对象，问答与管理
两条链路共享）、`data/agent_sessions.sqlite3`（仅 sqlite 会话后端）、`workspace/`（文件工具
沙箱）。三者职责不重叠：证据源 / 运行状态 / 临时材料。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/overview.md](docs/overview.md) | 产品定位、使用场景、功能清单与验收状态 |
| [docs/usage.md](docs/usage.md) | 安装、启动、调用、导入知识库、配置、观测、排障 |
| [docs/testing.md](docs/testing.md) | 测试结构、评测判据、质量基线 |
| [docs/design/architecture.md](docs/design/architecture.md) | 分层、流水线、推理层、检索、校验、接口 |
| [docs/design/answer-contract.md](docs/design/answer-contract.md) | 答案格式契约 |
| [docs/design/constraints.md](docs/design/constraints.md) | 当前设计约束与代价 |

包级说明：[问答服务](packages/agent/README.md) · [知识库引擎](packages/rag/README.md)。

## 许可证

MIT，见 [LICENSE](LICENSE)。
