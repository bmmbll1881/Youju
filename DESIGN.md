# DESIGN

## World

**档案馆的索引卡与卷宗编号。** 纸是米白的，字是打字机打上去的，引用编号盖成一枚朱红小印。
理由：这个产品唯一真正的机制就是「每条结论挂一个编号，编号能翻回原件」——这正是卷宗的做法。
它与"深色渐变 + 发光输入框"的通用 AI 界面处在两个世界，也正好承载"简约"：只有纸、墨、一条细线。

## Mode rules

Operate 模式：视觉世界只深入到**材质与字排**，不做场景化叙事。
首屏就是一个能用的提问框，不是"了解更多"。整个页面只有一个技术效果（引用片段的抽出动作）。

## Type

- 展示（h1/h2）：`"Songti SC", "Noto Serif SC", Georgia, serif`，字重 600，字距 -0.02em
- 正文：`system-ui, "PingFang SC", "Microsoft YaHei", sans-serif`
- 编号与度量：`ui-monospace, "SF Mono", Consolas, monospace` + `tabular-nums`（只用于引用编号与数字，不当装饰）
- 字阶：h1 `clamp(2.6rem, 6vw, 4.25rem)`（**不超过 6rem 上限**），h2 `clamp(1.6rem,3vw,2.1rem)`，正文 `1.0625rem/1.7`
- 行宽：正文 66ch；h1 不超过 14ch

> **未自托管说明**：仓库内没有字体文件，display 走系统衬线栈。宋体在不同平台回退不同（macOS Songti SC / Windows SimSun / Linux Noto Serif CJK），字重与字形会有差异。已在交付报告列为待补项（自托管 woff2）。

## Color

| token | 值 | 用途 |
|---|---|---|
| `--paper` | `#faf8f3` | 底色（纸） |
| `--surface` | `#fffdf8` | 输入框、答案纸面 |
| `--ink` | `#1a1917` | 正文墨色 |
| `--ink-2` | `#4a4741` | 次级正文 |
| `--muted` | `#78736a` | 注释、页脚 |
| `--rule` | `#ddd8cc` | 分隔线、边框 |
| `--seal` | `#9c3b2e` | 唯一强调色：印章/引用编号/主按钮 |
| `--seal-ink` | `#fffdf8` | 印章上的字 |

对比度：`--ink` on `--paper` = 14.8:1；`--ink-2` = 8.6:1；`--muted` = 4.6:1；`--seal` on `--paper` = 6.1:1；白字 on `--seal` = 6.0:1。全部过 4.5:1。
**无紫色、无渐变文字、无发光。**

## Composition

- 单列 `.wrap`，宽 `min(100% - 2*gutter, 1080px)`，正文列 66ch 居左
- `main > section` 高度 `calc(var(--h) * 100svh)`，`--h` 取 1 或 2
- hero：名字（尺寸最大）+ 一句 + 提问框 + 一行可核验的硬事实
- 每个 section 以 `h2` 开头，左侧一条 1px 竖线与正文区分（档案标签的暗示，不是装饰卡）
- 边界：所有块落在同一 `.wrap`，左右边缘严格相等

## Components & states

- **按钮对**：primary = 朱红实底白字（`提一个问题`）；secondary = 透明底墨字带 1px 边
- **提问框**：1px `--rule` 边，focus 时边框转 `--seal` 并加 3px 同色 outline（不发光）
- **引用标记 `[S1]`**：朱红小方印样式（`--seal` 底、白字、4px 圆角、tabular-nums），click 展开对应原文片段
- **答案纸面**：`--surface` 底 + 1px 左边线（≤1px，符合禁令）
- **状态**：hover（按钮 -1px、链接下划线绘制）、active（+1px）、focus-visible（2px seal outline offset 3px）、disabled（.5 透明）、loading（三点脉冲，2.5s 循环，reduced-motion 下静止）、error（朱红文字 + 恢复办法）、empty（一句干燥的说明）
- 半径：`--radius: 3px`，`--radius-pill` 仅用于引用标记

## Moment（整页唯一）

点击 `[S1]` 时，对应原文片段从**已可见的默认折叠态**展开：`grid-template-rows 0fr → 1fr` + 左边线延伸，320ms `--ease`。
不做打字机光标、不做 shimmer 骨架、不做逐节入场。

## Bans

- 深色底 + 发光输入框 + 圆形 logo 的通用 AI 界面
- 紫色/薰衣草紫（任何位置）
- 渐变文字、玻璃拟态、粒子背景
- 三张等尺寸"图标+标题+说明"卡片
- hero 大数字 + 小标签的指标模板
- 标题上方的 kicker/eyebrow 标签
- 逐节滚动淡入、卡片 tilt、轮播
