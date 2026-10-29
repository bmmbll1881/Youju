from datetime import UTC, datetime
from uuid import uuid4


def utc_now() -> datetime:
    """获取当前UTC时间的datetime对象"""
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    """生成带有自定义前缀和时间戳后缀的ID"""
    if not prefix or not prefix.endswith("_"):
        raise ValueError("prefix must be non-empty and end with '_'")
    return f"{prefix}{uuid4().hex}_{int(utc_now().timestamp())}"
