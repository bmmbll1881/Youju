import asyncio
import inspect
from pathlib import Path

import pytest


def pytest_pyfunc_call(pyfuncitem):
    """在未安装 pytest-asyncio 时运行协程测试 / Run coroutine tests without pytest-asyncio."""
    test_func = pyfuncitem.obj
    if inspect.iscoroutinefunction(test_func):
        asyncio.run(
            test_func(
                **{name: pyfuncitem.funcargs[name] for name in pyfuncitem._fixtureinfo.argnames}
            )
        )
        return True
    return None


@pytest.fixture(autouse=True)
def _fresh_price_cache():
    """单价是模块级缓存，每个用例前重置，保证 monkeypatch 环境变量一定生效。

    知识点：缓存需要在测试间隔离，否则前一条用例解析出的单价会污染后一条用例。
    """
    from text_react_agent.usage import reset_price_cache

    reset_price_cache()


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("WORK_SPACE", str(tmp_path))
    from text_react_agent import tools

    monkeypatch.setattr(tools, "WORK_SPACE", Path(tmp_path).resolve())
    return tmp_path
