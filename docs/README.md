# 文档导航

| 我想… | 看这篇 |
|---|---|
| 知道产品解决什么问题、有哪些功能、做到什么程度 | [overview.md](overview.md) |
| 5 分钟内跑起来、问第一个问题 | [根 README](../README.md) 的「快速开始」 |
| 查某个环境变量的含义、导入自己的文档、切换嵌入模型 | [usage.md](usage.md) |
| 理解检索、门控、比较、两跳、区间比较如何实现 | [design/architecture.md](design/architecture.md) |
| 看父子分块 / 向量索引 / 查询重写 / 多路召回怎么落地 | [design/advanced-retrieval.md](design/advanced-retrieval.md) |
| 知道答案为什么必须带 `[S1]` | [design/answer-contract.md](design/answer-contract.md) |
| 知道某项设计取舍的代价 | [design/constraints.md](design/constraints.md) |
| 看消融实验的效果数据与局限 | [overview.md §7](overview.md#7-效果对比消融实验) |
| 分清主链路与可选 / 调试入口、三处运行时目录 | [design/architecture.md §1.1、§7.1、§11](design/architecture.md#11-可选与调试入口不属主链路) |
| 加一条用例、跑评测、看覆盖率、跑代码减负体检 | [testing.md](testing.md) |
| 上线前逐项确认、出事怎么处置、怎么回滚 | [operations/](operations/README.md) · [生产就绪清单](operations/production-checklist.md) |
| **看这个项目一路怎么演进的**：每步做了什么、为什么、结果多少、还剩什么 | **[history.md](history.md)** |
| 看向量数据库为什么没上、什么条件下才该上 | [history.md §6.1](history.md) |
| 查某个面试知识点落在哪个模块、简历怎么写 | [interview/knowledge-map.md](interview/knowledge-map.md) · [interview/resume-highlights.md](interview/resume-highlights.md) |

`packages/*/README.md` 只写各组件自身的边界与单独运行方式；跨组件的安装、配置、架构与评测
一律以本目录为准。

演示语料（`packages/rag/demo/documents/*.md`）是被检索的数据，不属于文档体系。

## 文档分层

| 层 | 文件 | 性质 |
|---|---|---|
| 产品与使用 | `overview.md`、`usage.md`、`testing.md` | 长期有效，随功能更新 |
| 设计与契约 | `design/*.md` | 长期有效，改动前先读 |
| 运维 | `operations/*.md` | 长期有效，上线前逐项勾 |
| 过程记录 | `history.md` | **只增不改**：记录当时为什么这么决定，不随后续变化重写 |
| 面试材料 | `interview/*.md` | 与代码同步维护，用于讲解与简历 |
