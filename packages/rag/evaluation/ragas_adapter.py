"""RAGAS 评估模型适配和结构化输出清理。"""

import json
import re
from typing import Any


def repair_json_text(value: str) -> str:
    """清理模型输出中的思考标记、Markdown 代码块和 JSON 外层文本。"""
    cleaned = re.sub(r"<think>.*?</think>", "", value, flags=re.DOTALL).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        return json.dumps(json.loads(cleaned), ensure_ascii=False)
    except (TypeError, json.JSONDecodeError):
        return value


class RepairingLangchainLLMWrapper:
    """在 RAGAS 解析前清理 LangChain LLMResult 的文本输出。"""

    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.run_config = wrapper.run_config

    def set_run_config(self, run_config):
        self.run_config = run_config
        self.wrapper.set_run_config(run_config)

    def is_finished(self, response):
        return self.wrapper.is_finished(response)

    async def generate(self, *args, **kwargs):
        result = await self.wrapper.generate(*args, **kwargs)
        return self._repair(result)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.wrapper, name)

    @staticmethod
    def _repair(result):
        for generation_group in result.generations:
            for generation in generation_group:
                if hasattr(generation, "text") and generation.text:
                    generation.text = repair_json_text(generation.text)
                message = getattr(generation, "message", None)
                if message is not None and isinstance(message.content, str):
                    message.content = repair_json_text(message.content)
        return result

    def generate_text(self, *args, **kwargs):
        return self._repair(self.wrapper.generate_text(*args, **kwargs))

    async def agenerate_text(self, *args, **kwargs):
        return self._repair(await self.wrapper.agenerate_text(*args, **kwargs))


def build_ragas_models(provider: str, environment: dict[str, str]):
    """创建 RAGAS LLM 和 embedding 适配器。"""
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    if provider == "deepseek":
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=environment.get("RAGAS_LLM_MODEL", "deepseek-flash"),
            api_key=environment.get("DEEPSEEK_API_KEY") or environment.get("OPENAI_API_KEY"),
            base_url=environment.get("RAGAS_LLM_BASE_URL", "https://api.deepseek.com"),
            temperature=0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )
        evaluator = RepairingLangchainLLMWrapper(LangchainLLMWrapper(llm))
    elif provider == "ollama":
        from langchain_ollama import ChatOllama

        llm = ChatOllama(
            model=environment.get("RAGAS_LLM_MODEL", "qwen3:4b"),
            base_url=environment.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            temperature=0,
            disable_streaming=True,
            reasoning=False,
            num_ctx=4096,
            num_predict=128,
            keep_alive="5m",
            client_kwargs={"timeout": 600},
            async_client_kwargs={"timeout": 600},
        )
        evaluator = RepairingLangchainLLMWrapper(LangchainLLMWrapper(llm))
    else:
        raise ValueError(f"unsupported RAGAS provider: {provider}")

    try:
        from langchain_ollama import OllamaEmbeddings

        embeddings = LangchainEmbeddingsWrapper(
            OllamaEmbeddings(
                model=environment.get("RAGAS_EMBEDDING_MODEL", "qwen3-embedding:4b"),
                base_url=environment.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            )
        )
    except ImportError:
        embeddings = None
    return evaluator, embeddings
