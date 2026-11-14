# context.py
"""长会话上下文压缩：把早期对话压成结构化摘要，保留最近若干轮原文。

设计要点（都是踩过的坑）：

1. **参数用关键字传**。早期版本 ``compress_conversation(history, llm, task, system_prompt, ...)``
   的调用方把 ``system`` 与 ``initial_task`` 传反了，压缩后系统提示词变成一条 user 消息、
   任务变成 system 提示词——只在长会话触发，日志里看不出异常，模型行为却完全跑偏。
2. **摘要必须保留「已经答过的结论」**。只写「用户目标 + 待办」会让压缩后的模型重复检索已答过的问题，
   或忘掉带引用编号的事实。
3. **保留窗口要对齐到用户提问**。按条数硬切可能把 recent 窗口切在 assistant 或 observation 中间，
   留下半截工具输出，模型会读到没有上下文的残句。
"""

import threading
from collections.abc import Awaitable, Callable

from text_react_agent.config import config
from text_react_agent.logger import log_event

# 知识点：全局可变状态必须加锁。改造前用 ``set[int]`` + ``id(messages)``，既没有锁
# （GIL 只保证单条字节码原子，不保证 check-then-act 的复合操作），又因 list 不可
# weakref、id 可能在对象回收后被复用而误判为「同一会话正在压缩」。
# 这里改成 dict[id, messages]：持有对消息列表的**强引用**，压缩期间该对象不会被回收，
# id 复用问题自然消失；再用 threading.Lock 把 check-then-act 变成原子段。
_compressing: dict[int, list[dict]] = {}
_compressing_lock = threading.Lock()

# LLM 调用类型别名
LLMCallable = Callable[[list[dict[str, str]], str | None, str, int | None], Awaitable[str]]

#: 摘要最大字符数（超过会被截断，避免摘要本身把上下文又撑爆）
SUMMARY_MAX_CHARS = 2000

#: 摘要提示词：分节写清楚，尤其要保留「已确认的结论与引用」
SUMMARY_PROMPT = """请把下面的对话历史压缩成结构化摘要，供后续对话继续使用。

必须包含以下小节：
1. 用户目标：用户最终想解决什么
2. 已确认的结论：已经得出的事实/数字/条款，**必须保留原文引用编号（如 [S1]）**，
   并注明出自哪个知识库或文件
3. 已读/已写文件：读过的材料与写过的产物
4. 失败与拒答：哪些问题因为证据不足被拒答，原因是什么
5. 未完成工作：还没做的事

要求：
- 只保留对后续回答有用的信息，不要复述寒暄
- 数字、日期、比例、条款编号要原样保留，不要四舍五入或改写
- 若某条结论当时引用了 [S1]，摘要里也要带上，否则后续无法追溯

对话历史：
{conversation}
"""

SUMMARY_SKILL_PROMPT = (
    "你是对话压缩助手：把长对话压成结构化摘要，重点保留已确认的结论、数字与引用编号，"
    "供后续对话继续使用。"
)


def estimate_tokens(messages: list[dict]) -> int:
    """粗略估算消息列表的 token 数：按字符数除以 4 估算。"""
    return len(str(messages)) // 4


def should_compress(messages: list[dict], limit: int) -> bool:
    """判断是否需要压缩：估算 token 超过限制且消息数大于 4。"""
    return estimate_tokens(messages) > limit and len(messages) > 4


def _first_user_message(messages: list[dict]) -> str:
    """会话的第一条用户消息，作为压缩后要保留的「初始任务」。"""
    for message in messages:
        if message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def _align_to_user_turn(messages: list[dict], keep_recent: int) -> list[dict]:
    """取最近 ``keep_recent`` 条，并把起点挪到一条用户提问上。

    直接硬切会让 recent 以 assistant（半句结论）或 observation（工具输出）开头，
    模型看到的是没有提问的残片。这里从头向后跳过，直到遇到 user。
    """
    if keep_recent <= 0:
        return []
    window = messages[-keep_recent:]
    for index, message in enumerate(window):
        if message.get("role") == "user":
            return window[index:]
    # 窗口内没有用户消息（极少见）：退回硬切，但至少保证有内容
    return window


async def compress_conversation(
    messages: list[dict],
    llm_call: LLMCallable,
    *,
    system_msg: str,
    keep_recent: int = config.context_keep_recent_messages,
    session_id: str = "",
    step: int | None = None,
) -> list[dict]:
    """压缩对话历史，生成摘要并保留最近的消息。

    参数全部用关键字传：早期位置参数版本被调用方传反过 ``system_msg`` 与初始任务，
    导致压缩后系统提示词变成用户消息（长会话才触发，很难发现）。

    Args:
        messages: 当前完整消息列表（含 system / user / assistant）
        llm_call: 异步 LLM 调用，签名 ``async (messages, skill_prompt, session_id, step) -> str``
        system_msg: 系统提示词原文，压缩后要原样放回 system 位
        keep_recent: 保留最近的消息条数（会向前对齐到用户提问）
        session_id: 会话 id（日志与用量归集）
        step: 当前步数（日志）

    Returns:
        压缩后的消息列表；无法压缩或摘要失败时返回原始 ``messages``（调用方按同一对象判断）。
    """
    key = id(messages)
    with _compressing_lock:
        if key in _compressing:
            return messages
        _compressing[key] = messages
    try:
        recent_messages = _align_to_user_turn(messages, keep_recent)
        condensed_count = len(messages) - len(recent_messages)
        if condensed_count <= 1:
            return messages

        to_condense = messages[:condensed_count]
        initial_task = _first_user_message(messages)
        early_messages = [
            message
            for message in to_condense
            if message.get("role") != "system"
            and not (message.get("role") == "user" and message.get("content") == initial_task)
        ]
        if not early_messages:
            return messages  # 窗口外只有系统提示/初始任务，无可浓缩内容

        conversation_text = "".join(
            f"{message.get('role', '')}: {message.get('content', '')}\n"
            for message in early_messages
        )
        summary_prompt = SUMMARY_PROMPT.replace("{conversation}", conversation_text)

        try:
            summary = await llm_call(
                [{"role": "user", "content": summary_prompt}],
                SUMMARY_SKILL_PROMPT,
                session_id,
                step,
            )
            summary = (summary or "").strip()[:SUMMARY_MAX_CHARS]
        except Exception as error:
            # 摘要失败就保留原历史：宁可上下文长一点，也不能丢信息
            log_event("context_compression_error", session_id, step, error=str(error))
            return messages

        new_messages: list[dict] = [{"role": "system", "content": system_msg}] if system_msg else []
        if not new_messages:
            system_messages = [m for m in messages if m.get("role") == "system"]
            if system_messages:
                new_messages.append(system_messages[0])
        if initial_task:
            new_messages.append({"role": "user", "content": initial_task})
        new_messages.append(
            {"role": "assistant", "content": f"Summary of earlier conversation:\n{summary}"}
        )
        new_messages.extend(recent_messages)
        log_event(
            "context_compressed",
            session_id,
            step,
            condensed=len(early_messages),
            kept=len(recent_messages),
            summary_chars=len(summary),
        )
        return new_messages

    finally:
        with _compressing_lock:
            _compressing.pop(key, None)
