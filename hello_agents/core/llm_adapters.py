"""LLM 提供商适配器"""

from abc import ABC, abstractmethod
import asyncio
import time
from typing import Any, AsyncIterator, Dict, Iterator, List

from openai import OpenAI

from .llm_response import LLMResponse, LLMToolResponse, ToolCall


class BaseLLMAdapter(ABC):
    def __init__(self, model, api_key, base_url, timeout=60):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout

    @abstractmethod
    def invoke(self, messages, **kwargs) -> LLMResponse:
        ...

    async def astream_invoke(self, messages: List[Dict], **kwargs) -> AsyncIterator[str]:
        """异步流式调用（子类可选实现真正的异步）

        默认实现：使用队列 + 线程池包装同步流式方法
        """
        queue = asyncio.Queue()
        loop = asyncio.get_event_loop()

        def _stream_to_queue():
            try:
                for chunk in self.stream_invoke(messages, **kwargs):
                    asyncio.run_coroutine_threadsafe(queue.put(chunk), loop)
            except Exception as e:
                asyncio.run_coroutine_threadsafe(queue.put(e), loop)
            finally:
                asyncio.run_coroutine_threadsafe(queue.put(None), loop)

        # 在线程池中运行同步流式方法
        loop.run_in_executor(None, _stream_to_queue)

        # 从队列中逐个取出 chunk
        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    @abstractmethod
    def stream_invoke(self, messages, **kwargs) -> Iterator[str]:
        ...

    @abstractmethod
    def invoke_with_tools(self, messages, tools, tool_choice="auto", **kwargs) -> LLMToolResponse:
        ...


class OpenAIAdapter(BaseLLMAdapter):
    def __init__(self, model, api_key, base_url, timeout=60):
        super().__init__(model, api_key, base_url, timeout)
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )

    def invoke(self, messages, **kwargs):
        start = time.time()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            **kwargs,
        )
        choice = response.choices[0]

        usage = {}
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return LLMResponse(
            content=choice.message.content or "",
            model=self.model,
            usage=usage,
            latency_ms=int((time.time() - start) * 1000),
            reasoning_content=getattr(choice.message, "reasoning_content", None),
        )

    def stream_invoke(self, messages, **kwargs):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            **kwargs,
        )
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            if delta:
                yield delta

    def invoke_with_tools(self, messages, tools, tool_choice="auto", **kwargs):
        start = time.time()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            **kwargs,
        )
        choice = response.choices[0]

        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=tc.function.arguments,
                    )
                )

        usage = {}
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return LLMToolResponse(
            content=choice.message.content,
            tool_calls=tool_calls,
            model=self.model,
            usage=usage,
            latency_ms=int((time.time() - start) * 1000),
        )
