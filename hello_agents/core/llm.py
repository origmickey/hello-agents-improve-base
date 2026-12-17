import asyncio
import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import AsyncIterator, List, Dict

import time
from ..core.llm_response import LLMResponse, ToolCall, LLMToolResponse

# 加载 .env 文件中的环境变量
load_dotenv()





class HelloAgentsLLM:
    def __init__(
        self,
        model: str = None,
        apiKey: str = None,
        baseUrl: str = None,
        provider: str = "openai",
        timeout: int = 60,
        temperature: float = 0.7,
    ):
        self.model = model or os.getenv("LLM_MODEL_ID")
        self.provider = provider
        self.temperature = temperature
        self.last_call_stats = None

        apiKey = apiKey or os.getenv("LLM_API_KEY")
        baseUrl = baseUrl or os.getenv("LLM_BASE_URL")

        if not all([self.model, apiKey, baseUrl]):
            raise ValueError("模型ID、API密钥和服务地址必须被提供或在.env文件中定义。")

        if provider == "openai":
            from .llm_adapters import OpenAIAdapter
            self.adapter = OpenAIAdapter(
                model=self.model,
                api_key=apiKey,
                base_url=baseUrl,
                timeout=timeout,
            )
        else:
            raise ValueError(f"暂不支持的 provider: {provider}")

    def invoke(self, messages, **kwargs):
        if "temperature" not in kwargs:
            kwargs["temperature"] = self.temperature
        return self.adapter.invoke(messages, **kwargs)

    def think(self, messages, temperature=None):
        if temperature is not None:
            yield from self.adapter.stream_invoke(messages, temperature=temperature)
        else:
            yield from self.adapter.stream_invoke(messages, temperature=self.temperature)

    def invoke_with_tools(self, messages, tools, tool_choice="auto", **kwargs):
        return self.adapter.invoke_with_tools(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            **kwargs,
        )

    async def ainvoke(self, messages, **kwargs):
        """异步非流式调用（在线程池中执行同步适配器）"""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.invoke(messages, **kwargs),
        )

    async def ainvoke_with_tools(
        self,
        messages,
        tools,
        tool_choice="auto",
        **kwargs,
    ):
        """异步工具调用（在线程池中执行同步适配器）"""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.invoke_with_tools(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                **kwargs,
            ),
        )

    async def astream_invoke(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> AsyncIterator[str]:
        """
        真正的异步流式调用 LLM（使用 adapter 的异步实现）

        Args:
            messages: 消息列表
            **kwargs: 其他参数

        Yields:
            str: 流式响应的文本片段（实时返回）

        Example:
            async for chunk in llm.astream_invoke(messages):
                print(chunk, end="", flush=True)
        """
        # 使用 adapter 的异步流式方法
        async for chunk in self._adapter.astream_invoke(messages, **kwargs):
            yield chunk

        # 保存统计信息
        if hasattr(self._adapter, 'last_stats'):
            self.last_call_stats = self._adapter.last_stats
