# 运维手册（Runbook）

> 面向值班与发布：**出问题先看这里**。设计原理见 [design/](../design/)，配置项见 [usage.md §7](../usage.md)。

---

## 1. 服务形态与依赖

```
┌──────────────────────────────┐
│ app（问答服务 + MCP 子进程）  │──> LLM 端点（外部）
│  :8000                       │──> SQLite 数据卷 /data（**单写者**）
└──────────────────────────────┘──> Redis（可选，多 worker 会话共享）
```

**硬约束**：同一数据目录只能有一个写者。问答服务通过 MCP 子进程托管知识库引擎，
这是受支持形态；**不要再起一个 RAG HTTP 服务挂同一个卷**，否则 SQLite 写锁会互相踢。

---

## 2. 探针与端点

| 端点 | 语义 | 失败后果 | 谁调用 |
|---|---|---|---|
| `GET /health/live` | 进程能响应（**不查任何依赖**） | 重启容器 | k8s liveness |
| `GET /health/ready` | 工作区可写 + 会话后端可用 + 知识库后端可用 | 摘流量（不重启） | k8s readiness / 负载均衡 |
| `GET /health` | 兼容旧探活（`status`+`mcp`） | — | 旧脚本 |
| `GET /metrics` | JSON 快照（人看） | — | 人工排障 |

> 判据：`ready=false` 先看响应体里的 `workspace` / `session_backend` / `knowledge_backend` 哪一项
> 是 `error: ...`，不要盲目重启——重启解决不了 LLM/MCP 握手问题，只会放大故障。

---

## 3. SLO 与告警

| SLI | 目标（SLO） | 告警条件 | 处置入口 |
|---|---|---|---|
| 可用性（`/health/ready` 成功比例） | ≥ 99.5% / 30 天 | 连续 5 分钟 < 95% | §5.1 |
| 请求成功率（`react_agent_requests_total{class="5xx"}` 占比） | ≥ 99% | 5 分钟 5xx > 2% | §5.2 |
| 延迟（`react_agent_latency_p95_ms{route="/invoke"}`） | ≤ 8 s | 10 分钟 p95 > 12 s | §5.3 |
| 知识库拒答率（`react_agent_knowledge_queries{status="abstain"}` 占比） | ≤ 20% | 1 小时 > 35% | §5.4 |
| 成本（`react_agent_cost_cny_total` 每小时增量） | 按预算 | 超预算 120% | §5.5 |

指标口径见 `packages/agent/src/text_react_agent/metrics.py`；
评估质量基线（48 条端到端用例）见 [testing.md](../testing.md)。

---

## 4. 发布与回滚

### 4.1 发布前（必须全绿）

```bash
make preflight        # 生产配置校验 + ruff + mypy
make test             # 两个包全量测试
make cov              # 覆盖率门槛（RAG 88% / Agent 75%）
make eval             # 48 条端到端评测（离线确定性嵌入）
```

### 4.2 发布

```bash
docker compose build app
docker compose up -d app            # 滚动：先起新容器，就绪后再切流量
docker compose ps                   # 确认 healthy
```

### 4.3 回滚（≤ 1 分钟）

```bash
docker compose down app
docker tag traceable-kb-qa:previous traceable-kb-qa:local
docker compose up -d app
```

**数据兼容**：数据库迁移是**向前兼容**的（只加列/加索引，见 `db.py` 的 `schema_migrations`），
因此**回滚镜像不需要回滚数据**。唯一例外是本次新增的 `chunks.level` / `parent_id`——
旧镜像会忽略这两列，不影响读取。

---

## 5. 常见故障处置

### 5.1 `ready=false`，`database` 报错
1. `docker compose logs app | tail -50` 看是否有 `sqlite3.OperationalError: database is locked`；
2. 确认**没有第二个进程**占用同一卷（`fuser`/`lsof` 或检查是否有手工 CLI 在跑 `ingest`）；
3. 磁盘满也会表现成这个错误 → 看 `rag` 的 `disk_free_ratio` / `df -h`。

### 5.2 5xx 升高
```bash
curl -s localhost:8000/metrics | jq '.error_kinds, .requests'
```
- `configuration_error` → 配置缺失（多为 `CHAT_URL` / `DEEPSEEK_API_KEY`）；
- `upstream_*` → LLM 侧问题，看 `error_kinds` 与 `llm_retry` 日志（只记异常类型，不含密钥）；
- `knowledge_base_unavailable` → MCP 子进程挂了，见 `app.state.mcp_status`。

### 5.3 延迟升高
1. 先看 `latency_ms` 里是 `/invoke` 还是 `/stream`；
2. 语料变大后检查是否仍走 `exact` 引擎：`make bench` 给出成本结构，
   `RAG_RETRIEVAL_ENGINE=ivf`（配套 `RAG_IVF_NPROBE`）通常能降一个数量级；
3. 单次查询变慢但 CPU 不高 → 多半是 LLM RTT，不是本地检索。

### 5.4 拒答率突增（**最容易误判为"坏了"**）
按顺序排查：
1. 索引是否刚重建？`evidence_min_score` 是按**索引记录的嵌入后端**取的（0.12 确定性 / 0.20 语义），
   换模型但没重建索引会出现系统性偏移；
2. 是否是重写开关刚打开/关闭？`RAG_ENABLE_QUERY_REWRITE` 会改变召回分布；
3. 门控阈值是否被手工改过：`docker compose exec app env | grep EVIDENCE`；
4. 看单条失败原因：`curl /metrics | jq '.knowledge.by_reason'`。

### 5.5 成本异常
`usage.cost_cny` 与实际账单对不上时，先确认单价配置
（`LLM_PRICE_PROMPT_PER_MTOK` / `LLM_PRICE_COMPLETION_PER_MTOK`）是否为**当前官方价**，
再确认是否有人把 `MAX_STEPS` 调大（步数直接乘 token）。

---

## 6. 备份与恢复

| 内容 | 位置 | 频率 | 方式 |
|---|---|---|---|
| SQLite（事实源） | `/data/rag/*.sqlite3` | 每日 | `VACUUM INTO '/backup/rag-$(date).sqlite3'`（在线安全，不锁读） |
| 向量索引（派生） | `/data/rag/vectors/*.npz` | 可重建 | 不备份；丢了按 §6.2 重建 |
| 会话（SQLite 后端） | `/data/agent_sessions.sqlite3` | 每日 | 同上 |
| 配置 | `.env`（不在镜像里） | 变更即备份 | 密钥走部署系统的 secret 管理 |

**6.1 恢复**：停容器 → 覆盖 sqlite 文件 → 启容器 → `curl /health/ready` 必须 200。

**6.2 重建派生索引**（索引损坏/换嵌入模型）：
```bash
docker compose run --rm app react-agent ingest <目录> --kb <别名> --rebuild
```
重建期间服务可读（旧索引仍在），新版本激活是原子切指针。

---

## 7. 容量与参数

| 语料规模 | 建议 | 依据 |
|---|---|---|
| < 1 万 chunk | 默认（`exact`） | 命中缓存后扫描 < 1 ms |
| 1 万–10 万 | `RAG_RETRIEVAL_ENGINE=ivf`，`nprobe=8` | 实测 5 万 chunk 时 JSON 解析是瓶颈（见 bench） |
| > 10 万 | IVF + `RAG_ENABLE_QUERY_CACHE=true`（TTL ≤ 30 s） | 查询缓存复用热点问题 |
| 内存 | 每版本矩阵快照 ≈ 77 MB / 5 万 chunk；建议容器上限 ≥ 2 GB | `vector_cache_entries` 默认 2 |

---

## 8. 值班清单（5 分钟巡检）

```bash
curl -s localhost:8000/health/ready | jq            # ready=true?
curl -s localhost:8000/metrics | head -40
docker compose ps                                   # healthy?
df -h /data                                         # 余量 > 5%
docker compose logs --since 10m app | grep -c '"level": "ERROR"'
```
