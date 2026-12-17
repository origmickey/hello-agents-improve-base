import asyncio
import json
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, Optional

from ..core.agent import Agent
from ..core.config import Config
from ..core.lifecycle import EventType, LifecycleHook
from ..core.llm import HelloAgentsLLM
from ..core.message import Message
from ..core.streaming import StreamEvent, StreamEventType
from ..tools.registry import ToolRegistry
from ..tools.response import ToolStatus


DEFAULT_REACT_SYSTEM_PROMPT = """你是一个具备推理和行动能力的 AI 助手。

## 工作流程
你可以通过调用工具来完成任务：

1. **Thought 工具**：用于记录推理过程和分析。
2. **业务工具**：用于获取信息或执行操作。
3. **Finish 工具**：用于返回最终答案。

## 重要提醒
- 主动使用 Thought 工具记录推理过程。
- 可以多次调用工具获取信息。
- 只有在确信有足够信息时才调用 Finish。
"""


class ReActAgent(Agent):
    """基于 Function Calling 的 ReAct Agent"""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        tool_registry: Optional[ToolRegistry] = None,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        max_steps: int = 5,
    ):
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=system_prompt or DEFAULT_REACT_SYSTEM_PROMPT,
            config=config,
            tool_registry=tool_registry or ToolRegistry(),
        )
        self.max_steps = max_steps
        self._builtin_tools = {"Thought", "Finish"}

    def add_tool(self, tool):
        """添加工具到注册表"""
        self.tool_registry.register_tool(tool)

    # ==================== 同步入口 ====================

    def run(self, input_text: str, **kwargs) -> str:
        """同步运行 ReAct Agent"""
        session_start_time = datetime.now()

        try:
            final_answer = self._run_impl(
                input_text,
                session_start_time,
                **kwargs,
            )
            self._session_metadata["total_steps"] = getattr(
                self, "_current_step", 0
            )
            self._session_metadata["total_tokens"] = getattr(
                self, "_total_tokens", 0
            )
            return final_answer

        except Exception as e:
            if self.trace_logger:
                self.trace_logger.log_event(
                    "error",
                    {
                        "error_type": type(e).__name__,
                        "message": str(e),
                    },
                )
                self._finish_trace(
                    session_start_time,
                    getattr(self, "_current_step", 0),
                    "",
                    "error",
                )
            raise

    def _run_impl(
        self,
        input_text: str,
        session_start_time: datetime,
        **kwargs,
    ) -> str:
        """同步 ReAct 主循环"""
        messages = self._build_messages(input_text)
        tool_schemas = self._build_tool_schemas()

        current_step = 0
        total_tokens = 0

        if self.trace_logger:
            self.trace_logger.log_event(
                "message_written",
                {"role": "user", "content": input_text},
            )

        while current_step < self.max_steps:
            current_step += 1
            self._current_step = current_step

            response = self.llm.invoke_with_tools(
                messages=messages,
                tools=tool_schemas,
                tool_choice="auto",
                **kwargs,
            )

            if response.usage:
                total_tokens += response.usage.get("total_tokens", 0)
                self._total_tokens = total_tokens

            if self.trace_logger:
                self.trace_logger.log_event(
                    "model_output",
                    {
                        "content": response.content or "",
                        "tool_calls": len(response.tool_calls)
                        if response.tool_calls
                        else 0,
                        "usage": {
                            "total_tokens": response.usage.get(
                                "total_tokens", 0
                            )
                            if response.usage
                            else 0,
                            "cost": 0.0,
                        },
                    },
                    step=current_step,
                )

            if not response.tool_calls:
                final_answer = (
                    response.content or "抱歉，我无法回答这个问题。"
                )
                self.add_message(Message(input_text, "user"))
                self.add_message(Message(final_answer, "assistant"))
                self._finish_trace(
                    session_start_time,
                    current_step,
                    final_answer,
                    "success",
                )
                return final_answer

            messages.append({
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    }
                    for tc in response.tool_calls
                ],
            })

            for tc in response.tool_calls:
                try:
                    arguments = json.loads(tc.arguments)
                except json.JSONDecodeError as e:
                    result = f"工具参数格式错误: {e}"
                    if self.trace_logger:
                        self.trace_logger.log_event(
                            "tool_call",
                            {
                                "tool_name": tc.name,
                                "tool_call_id": tc.id,
                                "args": tc.arguments,
                            },
                            step=current_step,
                        )
                        self.trace_logger.log_event(
                            "tool_result",
                            {
                                "tool_name": tc.name,
                                "tool_call_id": tc.id,
                                "result": result,
                            },
                            step=current_step,
                        )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                    continue

                if self.trace_logger:
                    self.trace_logger.log_event(
                        "tool_call",
                        {
                            "tool_name": tc.name,
                            "tool_call_id": tc.id,
                            "args": arguments,
                        },
                        step=current_step,
                    )

                if tc.name == "Finish":
                    final_answer = arguments.get("answer", "")
                    self.add_message(Message(input_text, "user"))
                    self.add_message(Message(final_answer, "assistant"))
                    self._finish_trace(
                        session_start_time,
                        current_step,
                        final_answer,
                        "success",
                    )
                    return final_answer

                if tc.name == "Thought":
                    result = (
                        "已记录推理过程: "
                        f"{arguments.get('reasoning', '')}"
                    )
                else:
                    result = self._execute_tool_call(
                        tc.name,
                        arguments,
                    )

                if self.trace_logger:
                    self.trace_logger.log_event(
                        "tool_result",
                        {
                            "tool_name": tc.name,
                            "tool_call_id": tc.id,
                            "result": result,
                        },
                        step=current_step,
                    )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        final_answer = "抱歉，我无法在限定步数内完成这个任务。"
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(final_answer, "assistant"))
        self._finish_trace(
            session_start_time,
            current_step,
            final_answer,
            "timeout",
        )
        return final_answer

    # ==================== 异步入口 ====================

    async def arun(
        self,
        input_text: str,
        on_start: LifecycleHook = None,
        on_step: LifecycleHook = None,
        on_tool_call: LifecycleHook = None,
        on_finish: LifecycleHook = None,
        on_error: LifecycleHook = None,
        **kwargs,
    ) -> str:
        """异步运行 ReAct Agent"""
        session_start_time = datetime.now()
        current_step = 0

        await self._emit_event(
            EventType.AGENT_START,
            on_start,
            input_text=input_text,
        )

        try:
            messages = self._build_messages(input_text)
            tool_schemas = self._build_tool_schemas()

            total_tokens = 0

            if self.trace_logger:
                self.trace_logger.log_event(
                    "message_written",
                    {"role": "user", "content": input_text},
                )

            while current_step < self.max_steps:
                current_step += 1
                self._current_step = current_step

                await self._emit_event(
                    EventType.STEP_START,
                    on_step,
                    step=current_step,
                )

                response = await self.llm.ainvoke_with_tools(
                    messages=messages,
                    tools=tool_schemas,
                    tool_choice="auto",
                    **kwargs,
                )

                if response.usage:
                    total_tokens += response.usage.get("total_tokens", 0)
                    self._total_tokens = total_tokens

                if self.trace_logger:
                    self.trace_logger.log_event(
                        "model_output",
                        {
                            "content": response.content or "",
                            "tool_calls": len(response.tool_calls)
                            if response.tool_calls
                            else 0,
                            "usage": {
                                "total_tokens": response.usage.get(
                                    "total_tokens", 0
                                )
                                if response.usage
                                else 0,
                                "cost": 0.0,
                            },
                        },
                        step=current_step,
                    )

                if not response.tool_calls:
                    final_answer = (
                        response.content or "抱歉，我无法回答这个问题。"
                    )
                    self.add_message(Message(input_text, "user"))
                    self.add_message(Message(final_answer, "assistant"))

                    await self._emit_event(
                        EventType.AGENT_FINISH,
                        on_finish,
                        result=final_answer,
                        total_steps=current_step,
                        total_tokens=total_tokens,
                    )
                    self._finish_trace(
                        session_start_time,
                        current_step,
                        final_answer,
                        "success",
                    )
                    return final_answer

                messages.append({
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            },
                        }
                        for tc in response.tool_calls
                    ],
                })

                results = await self._execute_tools_async(
                    response.tool_calls,
                    current_step,
                    on_tool_call,
                )

                for tool_name, tool_call_id, result in results:
                    if tool_name == "Finish":
                        final_answer = result["final_answer"]
                        self.add_message(Message(input_text, "user"))
                        self.add_message(
                            Message(final_answer, "assistant")
                        )

                        await self._emit_event(
                            EventType.AGENT_FINISH,
                            on_finish,
                            result=final_answer,
                            total_steps=current_step,
                            total_tokens=total_tokens,
                        )
                        self._finish_trace(
                            session_start_time,
                            current_step,
                            final_answer,
                            "success",
                        )
                        return final_answer

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": result.get(
                            "content", str(result)
                        ),
                    })

                await self._emit_event(
                    EventType.STEP_FINISH,
                    on_step,
                    step=current_step,
                )

            final_answer = "抱歉，我无法在限定步数内完成这个任务。"
            self.add_message(Message(input_text, "user"))
            self.add_message(Message(final_answer, "assistant"))

            await self._emit_event(
                EventType.AGENT_FINISH,
                on_finish,
                result=final_answer,
                total_steps=current_step,
                total_tokens=total_tokens,
                status="timeout",
            )
            self._finish_trace(
                session_start_time,
                current_step,
                final_answer,
                "timeout",
            )
            return final_answer

        except Exception as e:
            await self._emit_event(
                EventType.AGENT_ERROR,
                on_error,
                error=str(e),
                error_type=type(e).__name__,
            )
            if self.trace_logger:
                self.trace_logger.log_event(
                    "error",
                    {
                        "error_type": type(e).__name__,
                        "message": str(e),
                    },
                    step=current_step,
                )
                self._finish_trace(
                    session_start_time,
                    current_step,
                    "",
                    "error",
                )
            raise

    async def _execute_tools_async(
        self,
        tool_calls,
        current_step: int,
        on_tool_call: LifecycleHook = None,
    ):
        """异步执行工具：内置工具串行，用户工具并行"""
        results = []
        builtin = []
        user_tools = []

        for tc in tool_calls:
            if tc.name in self._builtin_tools:
                builtin.append(tc)
            else:
                user_tools.append(tc)

        # 1. 内置工具串行
        for tc in builtin:
            try:
                arguments = json.loads(tc.arguments)
            except json.JSONDecodeError as e:
                results.append((
                    tc.name,
                    tc.id,
                    {"content": f"工具参数格式错误: {e}"},
                ))
                continue

            await self._emit_event(
                EventType.TOOL_CALL,
                on_tool_call,
                tool_name=tc.name,
                tool_call_id=tc.id,
                args=arguments,
                step=current_step,
            )

            if tc.name == "Finish":
                final_answer = arguments.get("answer", "")
                results.append((
                    tc.name,
                    tc.id,
                    {
                        "finished": True,
                        "final_answer": final_answer,
                        "content": final_answer,
                    },
                ))
            else:
                results.append((
                    tc.name,
                    tc.id,
                    {
                        "content": (
                            "已记录推理过程: "
                            f"{arguments.get('reasoning', '')}"
                        )
                    },
                ))

        # 2. 用户工具并行
        semaphore = asyncio.Semaphore(
            self.config.max_concurrent_tools
        )

        async def run_one(tc):
            async with semaphore:
                try:
                    arguments = json.loads(tc.arguments)
                except json.JSONDecodeError as e:
                    return (
                        tc.name,
                        tc.id,
                        {"content": f"工具参数格式错误: {e}"},
                    )

                await self._emit_event(
                    EventType.TOOL_CALL,
                    on_tool_call,
                    tool_name=tc.name,
                    tool_call_id=tc.id,
                    args=arguments,
                    step=current_step,
                )

                tool = self.tool_registry.get_tool(tc.name)
                if not tool:
                    return (
                        tc.name,
                        tc.id,
                        {"content": f"未找到工具 {tc.name}"},
                    )

                response = await tool.arun_with_timing(arguments)

                if response.status == ToolStatus.ERROR:
                    code = (
                        response.error_info.get("code", "UNKNOWN")
                        if response.error_info
                        else "UNKNOWN"
                    )
                    content = f"错误 [{code}]: {response.text}"
                elif response.status == ToolStatus.PARTIAL:
                    content = f"部分成功: {response.text}"
                else:
                    content = response.text

                truncate_result = self.truncator.truncate(
                    tool_name=tc.name,
                    output=content,
                )
                return (
                    tc.name,
                    tc.id,
                    {"content": truncate_result["preview"]},
                )

        if user_tools:
            user_results = await asyncio.gather(
                *[run_one(tc) for tc in user_tools]
            )
            results.extend(user_results)

        return results

    # ==================== 消息与 Schema ====================

    def _build_messages(self, input_text: str) -> List[Dict[str, str]]:
        """构建当前 LLM 调用的 messages"""
        messages = []

        if self.system_prompt:
            messages.append({
                "role": "system",
                "content": self.system_prompt,
            })

        for msg in self.get_history():
            if msg.role == "summary":
                messages.append({
                    "role": "system",
                    "content": f"[历史摘要]\n{msg.content}",
                })
            elif msg.role in ("user", "assistant"):
                messages.append({
                    "role": msg.role,
                    "content": msg.content,
                })

        messages.append({
            "role": "user",
            "content": input_text,
        })

        return messages

    def _build_tool_schemas(self) -> List[Dict[str, Any]]:
        """ReAct 内置工具 + 用户工具 Schema"""
        schemas = [
            {
                "type": "function",
                "function": {
                    "name": "Thought",
                    "description": (
                        "分析问题，制定策略，记录推理过程。"
                        "在需要思考时调用此工具。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reasoning": {
                                "type": "string",
                                "description": "你的推理过程和分析",
                            }
                        },
                        "required": ["reasoning"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "Finish",
                    "description": (
                        "当你有足够信息得出结论时，"
                        "使用此工具返回最终答案。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "answer": {
                                "type": "string",
                                "description": "最终答案",
                            }
                        },
                        "required": ["answer"],
                    },
                },
            },
        ]

        schemas.extend(super()._build_tool_schemas())
        return schemas

    def _finish_trace(
        self,
        start_time: datetime,
        steps: int,
        answer: str,
        status: str,
    ):
        """记录 session_end 并关闭 Trace"""
        if not self.trace_logger:
            return

        duration = (datetime.now() - start_time).total_seconds()
        self.trace_logger.log_event(
            "session_end",
            {
                "duration": duration,
                "total_steps": steps,
                "final_answer": answer,
                "status": status,
            },
        )
        self.trace_logger.finalize()


    async def arun_stream(
        self,
        input_text: str,
        on_start: LifecycleHook = None,
        on_step: LifecycleHook = None,
        on_tool_call: LifecycleHook = None,
        on_finish: LifecycleHook = None,
        on_error: LifecycleHook = None,
        **kwargs
    ) -> AsyncGenerator[StreamEvent, None]:
        """
        ReActAgent 真正的流式执行

        实时返回：
        - LLM 输出的每个文本块
        - 工具调用的开始和结束
        - 步骤的开始和结束

        Args:
            input_text: 用户问题
            on_start: 开始钩子
            on_step: 步骤钩子
            on_tool_call: 工具调用钩子
            on_finish: 完成钩子
            on_error: 错误钩子
            **kwargs: 其他参数

        Yields:
            StreamEvent: 流式事件
        """
        session_start_time = datetime.now()

        # 发送开始事件
        yield StreamEvent.create(
            StreamEventType.AGENT_START,
            self.name,
            input_text=input_text
        )

        await self._emit_event(EventType.AGENT_START, on_start, input_text=input_text)

        try:
            # 构建消息列表
            messages = self._build_messages(input_text)
            tool_schemas = self._build_tool_schemas()

            current_step = 0
            final_answer = None

            print(f"\n🤖 {self.name} 开始处理问题: {input_text}")

            while current_step < self.max_steps:
                current_step += 1

                # 发送步骤开始事件
                yield StreamEvent.create(
                    StreamEventType.STEP_START,
                    self.name,
                    step=current_step,
                    max_steps=self.max_steps
                )

                await self._emit_event(EventType.STEP_START, on_step, step=current_step)

                print(f"\n--- 第 {current_step} 步 ---")

                # LLM 流式调用
                full_response = ""
                tool_calls_data = []

                try:
                    # 使用 LLM 的异步流式方法
                    async for chunk in self.llm.astream_invoke(messages, **kwargs):
                        full_response += chunk

                        # 发送 LLM 输出块
                        yield StreamEvent.create(
                            StreamEventType.LLM_CHUNK,
                            self.name,
                            chunk=chunk,
                            step=current_step
                        )

                        print(chunk, end="", flush=True)

                    print()  # 换行

                except Exception as e:
                    error_msg = f"LLM 调用失败: {str(e)}"
                    print(f"❌ {error_msg}")

                    yield StreamEvent.create(
                        StreamEventType.ERROR,
                        self.name,
                        error=error_msg,
                        step=current_step
                    )

                    await self._emit_event(EventType.AGENT_ERROR, on_error, error=error_msg)
                    break

                # 解析工具调用（需要完整响应）
                # 注意：流式输出后需要重新调用 LLM 获取 tool_calls
                # 这里简化处理：使用非流式调用获取工具调用
                try:
                    response = self.llm.invoke_with_tools(
                        messages=messages,
                        tools=tool_schemas,
                        tool_choice="auto",
                        **kwargs
                    )

                    tool_calls = response.tool_calls

                    if not tool_calls:
                        # 没有工具调用，直接返回
                        final_answer = response.content or full_response or "抱歉，我无法回答这个问题。"

                        yield StreamEvent.create(
                            StreamEventType.AGENT_FINISH,
                            self.name,
                            result=final_answer,
                            total_steps=current_step
                        )

                        await self._emit_event(EventType.AGENT_FINISH, on_finish, result=final_answer)

                        # 保存到历史
                        self.add_message(Message(input_text, "user"))
                        self.add_message(Message(final_answer, "assistant"))

                        return

                    # 添加助手消息到历史
                    messages.append({
                        "role": "assistant",
                        "content": response.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments
                                }
                            }
                            for tc in tool_calls
                        ]
                    })

                    # 执行工具调用
                    tool_results = await self._execute_tools_async_stream(
                        tool_calls,
                        current_step,
                        on_tool_call
                    )

                    # 发送工具结果事件并添加到消息
                    for tool_name, tool_call_id, result_dict in tool_results:
                        yield StreamEvent.create(
                            StreamEventType.TOOL_CALL_FINISH,
                            self.name,
                            tool_name=tool_name,
                            tool_call_id=tool_call_id,
                            result=result_dict["content"],
                            step=current_step
                        )

                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": result_dict["content"]
                        })

                        # 检查是否是 Finish 工具
                        if tool_name == "Finish":
                            try:
                                args = json.loads(tool_calls[0].arguments)
                                final_answer = args.get("answer", result_dict["content"])
                            except:
                                final_answer = result_dict["content"]

                            yield StreamEvent.create(
                                StreamEventType.AGENT_FINISH,
                                self.name,
                                result=final_answer,
                                total_steps=current_step
                            )

                            await self._emit_event(EventType.AGENT_FINISH, on_finish, result=final_answer)

                            # 保存到历史
                            self.add_message(Message(input_text, "user"))
                            self.add_message(Message(final_answer, "assistant"))

                            return

                    # 发送步骤完成事件
                    yield StreamEvent.create(
                        StreamEventType.STEP_FINISH,
                        self.name,
                        step=current_step
                    )

                except Exception as e:
                    error_msg = f"工具执行失败: {str(e)}"
                    print(f"❌ {error_msg}")

                    yield StreamEvent.create(
                        StreamEventType.ERROR,
                        self.name,
                        error=error_msg,
                        step=current_step
                    )

                    await self._emit_event(EventType.AGENT_ERROR, on_error, error=error_msg)
                    break

            # 达到最大步数
            if not final_answer:
                final_answer = "抱歉，已达到最大步数限制，无法完成任务。"

                yield StreamEvent.create(
                    StreamEventType.AGENT_FINISH,
                    self.name,
                    result=final_answer,
                    total_steps=current_step,
                    max_steps_reached=True
                )

                await self._emit_event(EventType.AGENT_FINISH, on_finish, result=final_answer)

                # 保存到历史
                self.add_message(Message(input_text, "user"))
                self.add_message(Message(final_answer, "assistant"))

        except Exception as e:
            error_msg = f"Agent 执行失败: {str(e)}"

            yield StreamEvent.create(
                StreamEventType.ERROR,
                self.name,
                error=error_msg,
                error_type=type(e).__name__
            )

            await self._emit_event(EventType.AGENT_ERROR, on_error, error=error_msg)
            raise

    async def _execute_tools_async_stream(
        self,
        tool_calls: List[Any],
        current_step: int,
        on_tool_call: LifecycleHook = None
    ) -> List[tuple]:
        """
        异步执行工具调用（流式版本，发送工具调用开始事件）

        Args:
            tool_calls: 工具调用列表
            current_step: 当前步骤
            on_tool_call: 工具调用钩子

        Returns:
            List[tuple]: (tool_name, tool_call_id, result_dict) 列表
        """
        results = []

        # 分组：内置工具 vs 用户工具
        builtin_calls = [tc for tc in tool_calls if tc.name in self._builtin_tools]
        user_calls = [tc for tc in tool_calls if tc.name not in self._builtin_tools]

        # 1. 串行执行内置工具
        for tc in builtin_calls:
            tool_name = tc.name
            tool_call_id = tc.id

            try:
                arguments = json.loads(tc.arguments)
            except json.JSONDecodeError as e:
                results.append((tool_name, tool_call_id, {"content": f"错误：参数格式不正确 - {str(e)}"}))
                continue

            # 触发工具调用事件
            await self._emit_event(
                EventType.TOOL_CALL,
                on_tool_call,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                args=arguments,
                step=current_step
            )

            # 执行内置工具
            if tool_name == "Thought":
                reasoning = arguments.get("reasoning", "")
                print(f"💭 思考: {reasoning}")
                result_content = f"已记录推理过程: {reasoning}"
            elif tool_name == "Finish":
                answer = arguments.get("answer", "")
                print(f"✅ 最终答案: {answer}")
                result_content = answer
            else:
                result_content = f"未知的内置工具: {tool_name}"

            results.append((tool_name, tool_call_id, {"content": result_content}))

        # 2. 并行执行用户工具
        if user_calls:
            max_concurrent = getattr(self.config, 'max_concurrent_tools', 3)
            semaphore = asyncio.Semaphore(max_concurrent)

            async def execute_one(tc):
                async with semaphore:
                    tool_name = tc.name
                    tool_call_id = tc.id

                    try:
                        arguments = json.loads(tc.arguments)
                    except json.JSONDecodeError as e:
                        return (tool_name, tool_call_id, {"content": f"错误：参数格式不正确 - {str(e)}"})

                    # 触发工具调用事件
                    await self._emit_event(
                        EventType.TOOL_CALL,
                        on_tool_call,
                        tool_name=tool_name,
                        tool_call_id=tool_call_id,
                        args=arguments,
                        step=current_step
                    )

                    print(f"🔧 调用工具: {tool_name}({arguments})")

                    # 异步执行工具
                    tool = self.tool_registry.get_tool(tool_name)
                    if not tool:
                        result_content = f"❌ 工具 {tool_name} 不存在"
                    else:
                        try:
                            tool_response = await tool.arun_with_timing(arguments)
                            result_content = tool_response.text

                            # 应用截断
                            truncate_result = self.truncator.truncate(
                                tool_name=tool_name,
                                output=result_content
                            )
                            result_content = truncate_result.get('preview', result_content)
                        except Exception as e:
                            result_content = f"❌ 工具执行失败: {str(e)}"

                    if result_content.startswith("❌"):
                        print(result_content)
                    else:
                        print(f"👀 观察: {result_content}")

                    return (tool_name, tool_call_id, {"content": result_content})

            # 并行执行
            user_results = await asyncio.gather(*[execute_one(tc) for tc in user_calls])
            results.extend(user_results)

        return results
