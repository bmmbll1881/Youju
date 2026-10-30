"""文本层面的共享工具：时间约束抽取与规范化。

``evidence``（证据门控）与 ``answer``（答案句子选择）都需要判断"问题里提到的
年份/季度是否出现在给定文本中"，避免两处各写一份正则而逐渐漂移。
"""

from __future__ import annotations

import re

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_QUARTER = re.compile(r"(?:第([一二三四1234])季度|[Qq]([1-4]))")
_QUARTER_NUMBER = {"一": "1", "二": "2", "三": "3", "四": "4"}


def temporal_constraints(text: str) -> list[str]:
    """抽取文本中的时间约束，季度统一规范为 ``Q1``-``Q4``，保持出现顺序去重。"""
    constraints = _YEAR.findall(text)
    for match in _QUARTER.finditer(text):
        quarter = match.group(1) or match.group(2)
        constraints.append(f"Q{_QUARTER_NUMBER.get(quarter, quarter)}")
    return list(dict.fromkeys(constraints))


def normalize_temporal_text(text: str) -> str:
    """把"第三季度"等写法统一成 ``Q3``，便于与 :func:`temporal_constraints` 比对。"""
    for chinese, digit in _QUARTER_NUMBER.items():
        text = text.replace(f"第{chinese}季度", f"Q{digit}")
    return re.sub(r"[Qq]([1-4])", lambda match: f"Q{match.group(1)}", text)
