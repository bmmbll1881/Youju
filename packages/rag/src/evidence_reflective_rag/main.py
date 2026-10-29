from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api import create_router
from .container import Container

# 1. 创建全局容器实例
container = Container()


# 2. 定义生命周期管理器
@asynccontextmanager
async def lifespan(
    app,
):  # 延迟执行 lifespan(app) 中的 app 是形式参数，真正的 app 对象是在应用启动时才传入的
    container.initialize()  # 启动时执行
    yield  # 应用运行期间
    # 关闭时执行（清理资源）


# 3. 创建 FastAPI 应用
app = FastAPI(title="Evidence Reflective TRACE RAG", lifespan=lifespan)

# 4. 注册路由
app.include_router(create_router(container))
