"""统一领域异常体系：把「内部失败」与「可对客户端暴露的稳定错误码」解耦。

解决问题
--------
改造前异常散落且语义混乱：``documents.py`` 用 ``DocumentError(ValueError)``、
``models.py`` 用 ``EmbeddingProviderUnavailable(RuntimeError)``，其余地方直接抛裸
``ValueError``。HTTP 层只能 ``str(exc)`` 回吐内部信息（可能含堆栈/文件路径），
既泄露实现细节，又让调用方无法按稳定 ``code`` 做分支。

设计要点（面试知识点）
----------------------
- **稳定错误码 + HTTP 状态 + public_message**：内部 ``detail`` 只进日志/链路追踪，
  对客户端只返回 ``code`` 与 ``public_message``，防止信息泄露。
- **多重继承保持向后兼容**：``DocumentError(RagError, ValueError)``、
  ``EmbeddingProviderUnavailable(RagError, RuntimeError)`` 让历史 ``except ValueError``
  / ``pytest.raises(RuntimeError)`` 仍然成立，同时纳入统一体系（C3 线性化可解析）。
- **显式调用 ``Exception.__init__``**：绕过多重继承下 ``super().__init__`` 的
  MRO 链式调用歧义，保证异常参数无论怎么组合都稳定。
"""

from __future__ import annotations

from typing import Any


class RagError(Exception):
    """所有 RAG 领域异常的基类。

    Attributes:
        code: 对客户端稳定的机器可读错误码（不随内部文案变化）。
        http_status: 建议映射到的 HTTP 状态码。
        public_message: 可安全回吐给客户端的通用文案（不含内部细节）。
        detail: 内部诊断信息，仅用于日志与 trace，绝不回吐。
    """

    code: str = "RAG_INTERNAL_ERROR"
    http_status: int = 500
    public_message: str = "服务内部错误，请稍后重试"

    def __init__(
        self,
        message: str = "",
        *,
        public_message: str | None = None,
        **context: Any,
    ) -> None:
        # 知识点：多重继承（RagError + ValueError/RuntimeError）下若走 super().__init__
        # 会进入另一父类的 __init__，行为不确定；直接调 Exception.__init__ 最稳妥。
        Exception.__init__(self, message or self.public_message)
        self.detail = message
        self.context = context
        if public_message is not None:
            self.public_message = public_message

    def to_public(self) -> dict[str, Any]:
        """可被 API 层直接序列化返回的稳定错误体（不含任何内部堆栈）。"""
        return {"error": {"code": self.code, "message": self.public_message}}


class DocumentError(RagError, ValueError):
    """文档解析/校验失败。保持 ``ValueError`` 继承以兼容既有调用与测试。"""

    code = "DOCUMENT_ERROR"
    http_status = 400
    public_message = "文档内容不合法或无法解析"


class EmbeddingProviderUnavailable(RagError, RuntimeError):
    """嵌入服务不可用。保持 ``RuntimeError`` 继承以兼容检索层降级捕获。"""

    code = "EMBEDDING_PROVIDER_UNAVAILABLE"
    http_status = 503
    public_message = "嵌入服务暂不可用"


class ConfigurationError(RagError):
    """配置非法（如枚举值错误、必填项缺失）。"""

    code = "CONFIGURATION_ERROR"
    http_status = 500
    public_message = "服务配置错误"


class IndexNotQueryable(RagError):
    """索引版本处于 building/failed 等不可查询状态。"""

    code = "INDEX_NOT_QUERYABLE"
    http_status = 409
    public_message = "索引尚不可查询"


class UploadRejected(RagError, ValueError):
    """上传被拒（超限、magic bytes 不匹配、非法编码）。继承 ValueError 兼容旧捕获。"""

    code = "UPLOAD_REJECTED"
    http_status = 413
    public_message = "上传内容被拒绝"


class AuthenticationError(RagError):
    """API Key 鉴权失败。"""

    code = "AUTHENTICATION_ERROR"
    http_status = 401
    public_message = "未授权访问"


__all__ = [
    "AuthenticationError",
    "ConfigurationError",
    "DocumentError",
    "EmbeddingProviderUnavailable",
    "IndexNotQueryable",
    "RagError",
    "UploadRejected",
]
