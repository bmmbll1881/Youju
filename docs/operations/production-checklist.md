# 生产就绪清单（Production Readiness Checklist）

> 上线前逐项打勾。每一条都能**被验证**（命令或指标），不是口号。
> 配套：[运维手册](README.md) · [配置](../usage.md#7-配置项) · [质量基线](../testing.md)

## 1. 配置与安全

| # | 检查项 | 验证方式 | 状态 |
|---|---|---|---|
| 1.1 | `ENVIRONMENT=production` 已设置 | `docker compose exec app env \| grep ENVIRONMENT` | ☐ |
| 1.2 | `AUTH_API_KEY` 非空且 ≥ 32 位随机 | `make check-config` 不报鉴权问题 | ☐ |
| 1.3 | `CORS_ALLOW_ORIGINS` 显式白名单（无 `*`） | 同上 | ☐ |
| 1.4 | `data_dir` / `WORKSPACE` 为绝对路径 | 同上 | ☐ |
| 1.5 | 嵌入后端非 `deterministic`（除非显式确认） | `curl /metrics \| jq .knowledge` | ☐ |
| 1.6 | 密钥只走 secret 管理，不进镜像/仓库 | `git grep -nE 'sk-[A-Za-z0-9]{20,}'` 无结果 | ☐ |
| 1.7 | `RAG_MCP_AUTO_SEED=false`（演示数据不灌入业务库） | `make check-config` 不报自动 seed | ☐ |
| 1.8 | 请求体上限与超时已按业务调整 | `MAX_BODY_BYTES` / `LLM_TIMEOUT` | ☐ |

## 2. 部署与生命周期

| # | 检查项 | 验证方式 | 状态 |
|---|---|---|---|
| 2.1 | 镜像非 root 运行 | `docker compose exec app id` → uid 10001 | ☐ |
| 2.2 | 依赖来自 `uv.lock`（`--frozen`） | 构建日志无依赖漂移 | ☐ |
| 2.3 | liveness 指向 `/health/live`，readiness 指向 `/health/ready` | 编排文件 | ☐ |
| 2.4 | `restart: unless-stopped` + 健康检查已配 | `docker compose ps` 显示 healthy | ☐ |
| 2.5 | 数据卷已挂载且可写 | `docker compose exec app touch /data/probe` | ☐ |
| 2.6 | 日志有轮转上限（json-file max-size） | 编排文件 | ☐ |
| 2.7 | 优雅停机：SIGTERM 后连接与子进程被回收 | `docker compose stop app` 日志有 `shutdown` | ☐ |

## 3. 可观测性

| # | 检查项 | 验证方式 | 状态 |
|---|---|---|---|
| 3.1 | 指标端点可读 | `curl -H "X-API-Key: $KEY" /metrics` | ☐ |
| 3.2 | 5 条 SLO 告警已配置（见 runbook §3） | 告警平台 | ☐ |
| 3.3 | 每个请求有 `X-Trace-Id`，日志可串联 | `curl -i /invoke` 看响应头 | ☐ |
| 3.4 | 错误分类可在指标里看到 | `curl /metrics \| jq .error_kinds` | ☐ |
| 3.5 | 知识库拒答原因有分布 | `curl /metrics \| jq .knowledge.by_reason` | ☐ |

## 4. 数据与恢复

| # | 检查项 | 验证方式 | 状态 |
|---|---|---|---|
| 4.1 | SQLite 每日备份任务已建 | 备份目录有当日文件 | ☐ |
| 4.2 | **恢复演练做过一次**（恢复后 `/health/ready`=200 且能问答） | 演练记录 | ☐ |
| 4.3 | 派生索引可重建（不依赖备份） | `react-agent ingest <目录> --kb <别名> --rebuild` | ☐ |
| 4.4 | 磁盘余量告警（< 5% 触发） | 监控平台 | ☐ |
| 4.5 | 数据目录只有一个写者 | `ps` 中无第二个进程持有该卷 | ☐ |

## 5. 质量门禁

| # | 检查项 | 验证方式 | 状态 |
|---|---|---|---|
| 5.1 | 两套测试全绿 | `make test` | ☐ |
| 5.2 | 覆盖率达标（RAG 88% / Agent 75%） | `make cov` | ☐ |
| 5.3 | 静态检查与类型检查零告警 | `make lint type` | ☐ |
| 5.4 | 端到端评测达标（48/48） | `make eval` | ☐ |
| 5.5 | 依赖漏洞扫描通过 | `make security` | ☐ |
| 5.6 | CI 门禁为 required check | 仓库设置 | ☐ |

## 6. 容量与体验

| # | 检查项 | 验证方式 | 状态 |
|---|---|---|---|
| 6.1 | 检索后端与语料规模匹配（见 runbook §7） | `make bench` | ☐ |
| 6.2 | 压测过目标 QPS（p95 达标） | 压测报告 | ☐ |
| 6.3 | 容器内存上限 ≥ 2 GB（或按规模调整） | 编排文件 | ☐ |
| 6.4 | 多 worker 时使用 `redis`/`sqlite` 会话后端 | `make check-config` | ☐ |

## 7. 变更管理

| # | 检查项 | 状态 |
|---|---|---|
| 7.1 | 本次变更已记录（改了什么、为什么、怎么回滚） | ☐ |
| 7.2 | 回滚命令演练过（runbook §4.3） | ☐ |
| 7.3 | 影响面评估：是否改契约（HTTP 字段 / MCP 工具） | ☐ |
| 7.4 | 值班已知晓本次变更与观察窗口 | ☐ |

---

## 附：本次「去玩具化」实际补的东西

| 玩具味 | 现在 |
|---|---|
| 没有部署工件，只能"本地 uv run" | 多阶段 `Dockerfile`（非 root / 健康检查 / 锁文件安装）+ `docker-compose.yml` + `Makefile` |
| 只有一个 `/health`，既当存活又当依赖 | `/health/live`、`/health/ready`（503 摘流量），旧 `/health` 保持兼容 |
| 指标只有 JSON，接不进监控 | 用采集器的 JSON 转换（如 Prometheus 的 json_exporter），项目不自造 exposition format |
| 配置没有环境概念，裸奔也能起 | `ENVIRONMENT=production` 启动即校验（鉴权/CORS/绝对路径/嵌入后端），一次列出全部问题 |
| `serve` 首跑自动灌演示知识库 | 生产默认关闭，需显式 `RAG_MCP_AUTO_SEED=true`；`doctor --full` 会说明跳过原因 |
| `workers=1` 写死 | `--workers` 可配，且多 worker + 内存会话会被校验拦下 |
