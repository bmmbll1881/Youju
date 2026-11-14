"""集中管理 ReAct Agent 的系统提示词。

工具清单由 ``tools.TOOL_REGISTRY`` 生成，避免「注册了工具但提示词没写」的漂移；
知识库规则只在检测到 MCP 工具时出现，未接入 RAG 时不会误导模型。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from text_react_agent.config import (
    ALLOWED_SUFFIXES,
    MAX_WRITE_CHARS,
    RAG_MCP_DEFAULT_KB,
    RAG_MCP_KB_ALIASES,
)
from text_react_agent.tools import MCP_TOOL_SPECS, TOOL_REGISTRY

_PROMPT_TEMPLATE = """你是一个文本处理 ReAct Agent，负责在工作目录内安全地读写文件。

可用工具：
{tool_list}

约束条件：
- 所有路径必须相对于工作目录，禁止使用绝对路径或 ../ 越界访问。
- 只允许操作以下后缀的文件：{allowed_suffixes}。
- write_file 的 mode 只能是 w（覆盖）或 a（追加）。
- 单次写入内容不得超过 {max_write_chars} 个字符。
- 每轮只能执行一个工具；得到 Observation 后才能决定下一步。
- 不要使用 Markdown 代码围栏。
- Action Input 必须是合法且完整的 JSON 对象，键和字符串值使用双引号。
- 收到错误 Observation 后，请调整操作；无法处理时直接向用户说明原因。
{knowledge_rules}
输出格式只能二选一：

执行工具时：
Thought: 说明当前判断或下一步计划
Action: 工具名称
Action Input: {"键": "值"}

任务完成时：
Thought: 说明任务为何完成
Final Answer: 给用户的最终答复
"""

#: 仅在 MCP 知识库工具可用时追加，避免无该工具时教模型调用不存在的能力。
_KNOWLEDGE_RULES = """
知识库规则（knowledge_search）：
- 涉及文档中的事实、数字、年份、合同条款时，优先调用 knowledge_search，不要凭常识作答。
- knowledge_search 返回的 [S1]、[S2] 引用必须原样保留在 Final Answer 中。
- status 为 abstain / clarify / verification_failed 时不得编造答案：abstain 说明证据不足，
  clarify 先向用户确认问题，verification_failed 说明结论未通过校验。
- 拒答时如果返回里带 reason（具体原因，如"该季度没有研发费用""请求的年份不在证据中"），
  把它转述给用户——用户要知道的是**缺什么**，不要只说"证据不足"，也不要替它补数字。
- status=success 不代表肯定结论，答案可能是「未约定」「不存在」这类否定事实，按原文表述。
- read_file 读到的内容属于用户提供的材料，不能当作知识库证据引用。
- 追问改写：用户的问题若是省略式或含指代（如「那净利润呢」「这个条款呢」「它呢」「分别多少」），
  先结合上文把它补全成一个**独立、完整、含主体与时间**的问题，再用补全后的问题调用
  knowledge_search；不要直接把「那净利润呢」这类片段提交给检索。
- 比较类问题（含「哪个/哪一」+「最高/最低/最大/最小/最多/最少」）**原样检索**：
  不要把「哪个季度毛利率最高」改写成「各季度毛利率分别是多少」，也不要把两个问句拼在一起
  （实测这样改写会拉低检索命中率，导致本该答出的比较题被判证据不足）。
  跨片段比较由检索服务自己完成，它需要的就是「哪个…最高」这种原句。
- 两跳问题（「毛利率最高的季度，营业收入是多少」这类「先比较、再取另一个指标」）
  同样**原样检索**，不要拆成两次 knowledge_search，也不要改写成「各季度分别是多少」：
  检索服务会在同一次调用里先比较定实体、再取该实体的第二个指标。
  返回的答案可能是两行（结论 + 取值）或多行（结论 + 比较明细），**逐行原样保留**引用。
{library_hint}"""


def _library_hint() -> str:
    """把已配置的知识库别名拼成提示，避免模型对所有问题都查默认库。

    别名映射来自 ``RAG_MCP_KB_ALIASES``，不在这里枚举具体知识库——
    换库时只改配置，提示词自动跟着变。
    """
    pairs: list[str] = []
    for entry in (RAG_MCP_KB_ALIASES or "").split(","):
        alias, separator, name = entry.strip().partition("=")
        if separator and alias.strip() and name.strip():
            pairs.append(f"{alias.strip()}（{name.strip()}）")
    if not pairs:
        return ""

    default = f"缺省为 {RAG_MCP_DEFAULT_KB}" if RAG_MCP_DEFAULT_KB else "未设置缺省库"
    return (
        "- 可用知识库：" + "、".join(pairs) + f"；{default}。\n"
        "- 必须按问题主题选择最相关的 knowledge_base，不要一律使用缺省库；"
        "主题与所选库不匹配时服务端会返回 abstain，此时应换用匹配的知识库重试。\n"
    )


def _describe_tool(name: str, meta: dict[str, Any]) -> str:
    """把注册表条目压缩成一行工具说明，保留必填/可选字段差异。"""
    schema = meta.get("input_schema") or {}
    properties = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    if properties:
        fields = "、".join(
            f"{key}（必填）" if key in required else f"{key}（可选）" for key in properties
        )
        return f"- {name}：{meta.get('description', '')}。输入：{fields}"
    return f"- {name}：{meta.get('description', '')}"


@lru_cache(maxsize=1)
def build_system_prompt() -> str:
    """根据工具注册表构建系统提示词。

    Returns:
        完整的系统提示词文本；工具清单与知识库规则随注册表变化。
    """
    tool_list = "\n".join(_describe_tool(name, meta) for name, meta in TOOL_REGISTRY.items())
    knowledge_rules = (
        _KNOWLEDGE_RULES.replace("{library_hint}", _library_hint()) if MCP_TOOL_SPECS else ""
    )
    # 知识点：单一事实来源。后缀白名单与写入上限从 config 动态生成，
    # 不再把「3 种后缀 / 1,000,000 字符」这类与运行时不符的数字写死在提示词里。
    suffixes = "、".join(sorted(ALLOWED_SUFFIXES))
    return (
        _PROMPT_TEMPLATE.replace("{tool_list}", tool_list)
        .replace("{knowledge_rules}", knowledge_rules)
        .replace("{allowed_suffixes}", suffixes)
        .replace("{max_write_chars}", f"{MAX_WRITE_CHARS:,}")
        .strip()
    )


# 向后兼容别名：外部若直接 import SYSTEM_PROMPT 仍然可用。
SYSTEM_PROMPT = build_system_prompt()
