"""解析模型返回的 ReAct 文本协议。

JSON 部分不再手写括号匹配：用一个模块级 ``json.JSONDecoder`` 的 ``raw_decode``
在指定偏移处解析对象（它内部已经正确处理字符串、转义与嵌套）。知识点：``raw_decode``
是标准库的「从任意位置解析一个 JSON 值」入口，比自写状态机少一类边界 bug
（转义引号、字符串里的花括号、Unicode 转义），行为上等价且更快。
"""

import json
import re
from dataclasses import dataclass

#: 复用一个解码器实例：``raw_decode`` 无状态，重复构造纯属浪费。
_JSON_DECODER = json.JSONDecoder()


@dataclass
class ParseResult:
    """一次协议解析的结果。"""

    thought: str = ""
    action: str | None = None
    action_input: dict | None = None
    final_answer: str | None = None
    error: str | None = None


def _strip_fences(text: str) -> str:
    """移除 Markdown 代码围栏，保留其中的协议内容。"""
    return "\n".join(
        line for line in text.splitlines() if not line.strip().startswith("```")
    ).strip()


def _extract_json_object(text: str, start: int) -> tuple[dict | None, int | None]:
    """从指定位置读取一个完整且独占后续内容的 JSON 对象。

    ``raw_decode`` 返回 ``(值, 结束位置)``；这里额外要求「对象之后除空白外没有其它内容」，
    与历史协议（``Action Input`` 必须是一整段 JSON）保持一致。
    """
    remainder = text[start:].lstrip()
    if not remainder.startswith("{"):
        return None, None
    brace_start = len(text) - len(remainder)
    try:
        parsed, end_pos = _JSON_DECODER.raw_decode(text, brace_start)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(parsed, dict) or text[end_pos:].strip():
        return None, None
    return parsed, end_pos


def parse_response(text: str) -> ParseResult:
    """优先解析最终答复，否则解析一次工具调用。"""
    text = _strip_fences(text)
    thought_match = re.search(
        r"Thought\s*:\s*((?:(?!^\s*(?:Action|Final Answer)\s*:)[\s\S])+)",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    thought = thought_match.group(1).strip() if thought_match else ""

    final_match = re.search(
        r"Final Answer\s*:\s*((?:(?!^\s*(?:Action|Final Answer)\s*:)[\s\S])+)",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if final_match:
        return ParseResult(thought=thought, final_answer=final_match.group(1).strip())

    action_match = re.search(r"Action\s*:\s*(\w+)", text, re.IGNORECASE)
    if not action_match:
        return ParseResult(thought=thought, error="缺少 Action 或 Action Input")

    input_header = re.search(r"Action Input\s*:\s*", text, re.IGNORECASE)
    if not input_header:
        return ParseResult(thought=thought, action=action_match.group(1), error="缺少 Action Input")

    action_input, _ = _extract_json_object(text, input_header.end())
    if not isinstance(action_input, dict):
        return ParseResult(
            thought=thought,
            action=action_match.group(1),
            error="Action Input 必须是有效的 JSON 对象",
        )
    return ParseResult(thought=thought, action=action_match.group(1), action_input=action_input)
