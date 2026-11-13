"""无副作用的产品默认值。

这里只定义常量：不读取环境变量、不加载 ``.env``、不触发配置校验。
因此 ``react_agent_cli._bootstrap_env()`` 与集成 demo 可以在注入环境变量之前安全导入，
不会出现「配置先求值、默认值后生效」的顺序问题。
"""

from __future__ import annotations

#: 没有 .env 时也能看到全部演示知识库的兜底别名。
#: 与 .env.example 的 RAG_MCP_KB_ALIASES 默认值一致，由测试钉住；环境变量可整体覆盖。
DEFAULT_KB_ALIASES = (
    "financial_report=财务报告,contract=合同条款,quarterly=季度经营数据,products=产品线数据"
)

#: 默认知识库别名，与 .env.example 的 RAG_MCP_DEFAULT_KB 一致。
DEFAULT_KB = "financial_report"

#: 文件工具（read_file / write_file）允许读写的后缀，与 .env.example 的 ALLOWED_SUFFIXES 一致。
#: 它只管 workspace 沙箱内的读写，与知识库导入格式（RAG 侧 SUPPORTED_DOC_SUFFIXES）是两回事；
#: 约定它是导入格式的子集：workspace 里能读的纯文本都能进知识库，反之不成立
#: （PDF / DOCX / HTML 可导入，但不允许文件工具读写）。由测试钉住这层关系。
DEFAULT_ALLOWED_SUFFIXES = ".txt,.md,.py,.json,.yml,.yaml,.example"
