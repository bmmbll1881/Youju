# 文档索引

本仓库的文档体系。根目录只保留 `README.md`（项目门面）与 `CHANGELOG.md`（版本变更），
其余文档按**用途**分放在本目录下，不再散落在各个包里。

## 目录结构

```text
docs/
├── README.md                 # 本文件：文档地图与维护约定
├── requirements.md           # 需求说明：目标、范围、验收指标
├── roadmap.md                # 路线图：阶段计划、依赖、约束、验收标准
├── design/                   # 设计文档
│   ├── architecture.md       # 系统设计：分层、流水线、模块职责、接口
│   ├── answer-contract.md    # 答案格式契约（Verifier 与 Gate 的依据）
│   └── decisions.md          # 技术决策记录（ADR）：为什么这样选、代价是什么
├── guides/                   # 使用说明
│   ├── usage.md              # 安装、启动、调用、配置、排障
│   ├── testing.md            # 测试结构、判分口径、评测与 CI
│   ├── learning-path.md      # 学习计划（L0–L6，按依赖顺序，含过关检验）
│   └── walkthrough-l0-l1.md  # L0/L1 逐步指导：读哪几行、预期看到什么、验收答案
└── progress.md               # 阶段记录：A1..A25 的时间线（追加式）
```

`packages/*/README.md` 只保留**包自身的边界**（职责、目录、如何单独运行），
跨包的安装、配置、架构与评测一律指向本目录，避免同一件事写两遍后走样。

演示语料（`packages/rag/demo/documents/*.md`）是被检索的**数据**，不属于文档体系。

## 我要做什么 → 看哪一篇

| 我想… | 看这篇 |
|---|---|
| 知道这个项目解决什么问题、做到什么程度 | [requirements.md](requirements.md) |
| 5 分钟内跑起来、问第一个问题 | [../README.md](../README.md) 的「快速开始」 |
| 查某个环境变量的含义 | [guides/usage.md](guides/usage.md#7-配置项) |
| 导入自己的文档、管理知识库、切换嵌入模型 | [guides/usage.md](guides/usage.md) |
| 理解检索、门控、比较、两跳、区间比较如何实现 | [design/architecture.md](design/architecture.md) |
| 知道答案为什么必须长成那样（`[S1]` 从哪来） | [design/answer-contract.md](design/answer-contract.md) |
| 知道某个设计取舍的代价 | [design/decisions.md](design/decisions.md) |
| 加一条用例、跑评测、看覆盖率 | [guides/testing.md](guides/testing.md) |
| 系统学这个项目（面试准备：读什么、改什么、怎么算过关） | [guides/learning-path.md](guides/learning-path.md) |
| 知道下一步做什么、按什么顺序、怎么算做完 | [roadmap.md](roadmap.md) |
| 这周改了什么、哪些还是坑 | [progress.md](progress.md)、[../CHANGELOG.md](../CHANGELOG.md) |

## 四类文档的分工

| 类别 | 回答的问题 | 读者 | 更新时机 |
|---|---|---|---|
| `requirements.md` | 做什么、不做什么、如何判定做到 | 使用者、评审者 | 范围或验收口径变化时 |
| `design/*` | 怎么实现、为什么这样实现 | 维护者 | 架构或关键算法变化时 |
| `guides/*` | 怎么用、怎么验证 | 使用者、贡献者 | 命令、配置、测试流程变化时 |
| `progress.md` | 哪一步做了什么、留了什么 | 维护者 | 每个可交付阶段结束时追加 |

`roadmap.md` 与 `progress.md` 是"计划 / 记录"的一对：前者只回答"接下来做什么、怎么验收"，
完成后把实际结果写进后者，不回头改计划（计划变更另行留痕）。

`CHANGELOG.md` 与 `progress.md` 的分工：前者面向**使用者**，按版本写「新增/变更/修复」；
后者面向**维护者**，按阶段写「目标/改动/验证/遗留」。只改实现的阶段进 `progress.md`，
对外可感知的行为变化才进 `CHANGELOG.md`。

## 维护约定

1. **一处一写**：同一事实只在一个文件里详细写，其他地方链接过去。发现重复就地合并。
2. **数字要可验证**：测试数、覆盖率、用例数写成可复现的命令结果，改代码后同步更新
   （见 [guides/testing.md](guides/testing.md) 的「基线数字怎么来的」）。
3. **不写"当初为什么"的流水账**：演进理由进 `progress.md`，`design/` 只保留**当前**的
   结构、约束与代价。
4. **新增文档前先问位置**：能不能并进现有文件？能就不新建。确实要新建时，
   按上表选目录，并在本文件的「目录结构」与「看哪一篇」两处登记。
5. **相对链接**：所有引用用仓库内相对路径，保证在 GitHub 与本地 IDE 都能跳转。

## 文档变更历史

| 日期 | 变更 |
|---|---|
| 2026-11-01 | 建立本体系：`packages/agent/docs/stage-report.md` 与 `mcp-rag-integration-plan.md`、`packages/rag/docs/answer-contract.md` 并入本目录；根 README 从 578 行精简为门面，深度内容下移到 `design/` 与 `guides/`；修正 7 处与实现矛盾的表述 |
