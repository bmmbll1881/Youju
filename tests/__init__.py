"""有据 2.0 测试套件：单元 / 适配器 / API / E2E 四层。

包初始化阶段先压低日志级别：``youju.api.app`` 在 import 期会 configure(structlog)，
逐用例 INFO 日志会淹没 pytest 与评测输出。
"""

import os

os.environ.setdefault("YOUJU_LOG_LEVEL", "WARNING")
