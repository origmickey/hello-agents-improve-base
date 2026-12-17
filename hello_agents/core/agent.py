from abc import ABC, abstractmethod
import asyncio
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from .config import Config
from .lifecycle import AgentEvent, EventType, LifecycleHook
from .llm import HelloAgentsLLM
from .message import Message

from ..context.history import HistoryManager
from ..context.token_counter import TokenCounter
from ..context.truncator import ObservationTruncator
from ..observability import TraceLogger
from ..tools.response import ToolStatus
from .session_store import SessionStore
import json
from hashlib import sha256

from hello_agents.skills import SkillLoader
from hello_agents.tools.builtin.skill_tool import SkillTool


class Agent(ABC):
    """Agent 基类"""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        tool_registry=None,
    ):
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.config = config or Config()
        self.tool_registry = tool_registry

        self.history_manager = HistoryManager(
            min_retain_rounds=self.config.min_retain_rounds,
            compression_threshold=self.config.compression_threshold,
        )

        self.truncator = ObservationTruncator(
            max_lines=self.config.tool_output_max_lines,
            max_bytes=self.config.tool_output_max_bytes,
            truncate_direction=self.config.tool_output_truncate_direction,
            output_dir=self.config.tool_output_dir,
        )

        self.token_counter = TokenCounter(model=self.llm.model)
        self._history_token_count = 0

        self.trace_logger = None
        if self.config.trace_enabled:
            self.trace_logger = TraceLogger(
                output_dir=self.config.trace_dir,
                sanitize=self.config.trace_sanitize,
                html_include_raw_response=self.config.trace_html_include_raw_response,
            )
            self.trace_logger.log_event(
                "session_start",
                {
                    "agent_name": self.name,
                    "agent_type": self.__class__.__name__,
                    "config": self.config.model_dump(),
                },
            )

        self._session_metadata = {
            "created_at": datetime.now().isoformat(),
            "total_tokens": 0,
            "total_steps": 0,
            "duration_seconds": 0,
        }



        self.session_store = None
        if self.config.session_enabled:
            self.session_store = SessionStore(
                session_dir=self.config.session_dir,
            )



        self.skill_loader = None

        if self.config.skills_enabled:
            from pathlib import Path

            self.skill_loader = SkillLoader(
                skills_dir=Path(self.config.skills_dir)
            )

            if self.config.skills_auto_register and self.tool_registry:
                skill_tool = SkillTool(skill_loader=self.skill_loader)
                self.tool_registry.register_tool(skill_tool)

        if self.config.subagent_enabled and self.tool_registry:
            self._register_task_tool()

    @property
    def _history(self) -> List[Message]:
        """向后兼容：_history 代理到 HistoryManager"""
        return self.history_manager.get_history()

    @_history.setter
    def _history(self, value: List[Message]):
        self.history_manager.clear()
        for msg in value:
            self.history_manager.append(msg)

    @abstractmethod
    def run(self, input_text: str, **kwargs) -> str:
        """同步运行入口，由子类实现"""
        pass

    async def arun(
        self,
        input_text: str,
        on_start: LifecycleHook = None,
        on_step: LifecycleHook = None,
        on_finish: LifecycleHook = None,
        on_error: LifecycleHook = None,
        **kwargs,
    ) -> str:
        """默认异步入口：把同步 run 放到线程池执行"""
        await self._emit_event(
            EventType.AGENT_START,
            on_start,
            input_text=input_text,
        )

        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None,
                lambda: self.run(input_text, **kwargs),
            )

            await self._emit_event(
                EventType.AGENT_FINISH,
                on_finish,
                result=result,
            )
            return result

        except Exception as e:
            await self._emit_event(
                EventType.AGENT_ERROR,
                on_error,
                error=str(e),
                error_type=type(e).__name__,
            )
            raise

    async def _emit_event(
        self,
        event_type: EventType,
        hook: LifecycleHook,
        **data,
    ):
        """创建并发出生命周期事件"""
        event = AgentEvent.create(event_type, self.name, **data)

        if hook is not None:
            try:
                timeout = getattr(self.config, "hook_timeout_seconds", 5.0)
                await asyncio.wait_for(hook(event), timeout=timeout)
            except asyncio.TimeoutError:
                if self.trace_logger:
                    self.trace_logger.log_event(
                        "hook_timeout",
                        {
                            "event_type": event_type.value,
                            "timeout": timeout,
                        },
                    )
            except Exception as e:
                if self.trace_logger:
                    self.trace_logger.log_event(
                        "hook_error",
                        {
                            "event_type": event_type.value,
                            "error": str(e),
                        },
                    )

    def add_message(self, message: Message):
        """添加消息，并增量更新历史 token 数"""
        self.history_manager.append(message)

        new_tokens = self.token_counter.count_message(message)
        self._history_token_count += new_tokens

        if self._should_compress():
            self._compress_history()

        if self.config.auto_save_enabled and self.session_store:
            history_len = len(self.get_history())
            if history_len % self.config.auto_save_interval == 0:
                self._auto_save()

    def clear_history(self):
        """清空历史"""
        self.history_manager.clear()
        self._history_token_count = 0
        self.token_counter.clear_cache()

    def get_history(self) -> List[Message]:
        """获取历史副本"""
        return self.history_manager.get_history()

    def _should_compress(self) -> bool:
        """判断是否需要压缩历史"""
        threshold = int(
            self.config.context_window * self.config.compression_threshold
        )
        return self._history_token_count > threshold

    def _compress_history(self):
        """压缩历史：摘要 + 保留最近 N 轮"""
        history = self.history_manager.get_history()

        if self.config.enable_smart_compression:
            summary = self._generate_smart_summary(history)
        else:
            summary = self._generate_simple_summary(history)

        self.history_manager.compress(summary)

        self._history_token_count = self.token_counter.count_messages(
            self.history_manager.get_history()
        )

    def _generate_simple_summary(self, history: List[Message]) -> str:
        """不调用 LLM 的简单摘要"""
        rounds = self.history_manager.estimate_rounds()
        user_msgs = sum(1 for msg in history if msg.role == "user")
        assistant_msgs = sum(1 for msg in history if msg.role == "assistant")

        return f"""此会话包含 {rounds} 轮对话：
- 用户消息：{user_msgs} 条
- 助手消息：{assistant_msgs} 条
- 总消息数：{len(history)} 条

（历史已压缩，保留最近 {self.config.min_retain_rounds} 轮完整对话）"""

    def _generate_smart_summary(self, history: List[Message]) -> str:
        """调用轻量 LLM 生成结构化摘要"""
        boundaries = self.history_manager.find_round_boundaries()

        if len(boundaries) <= self.config.min_retain_rounds:
            return self._generate_simple_summary(history)

        keep_from_index = boundaries[-self.config.min_retain_rounds]
        to_compress = history[:keep_from_index]

        if not to_compress:
            return self._generate_simple_summary(history)

        history_text = self._format_history_for_summary(to_compress)

        summary_prompt = f"""请将以下对话历史压缩为结构化摘要：

## 对话历史
{history_text}

## 摘要要求
1. 任务目标
2. 关键决策
3. 已完成工作
4. 待处理事项
5. 重要发现
"""

        try:
            summary_llm = self._get_summary_llm()
            messages = [
                {
                    "role": "system",
                    "content": "你是一个专业的对话摘要助手，擅长提取关键信息。",
                },
                {
                    "role": "user",
                    "content": summary_prompt,
                },
            ]

            summary_resp = summary_llm.invoke(
                messages,
                temperature=self.config.summary_temperature,
                max_tokens=self.config.summary_max_tokens,
            )
            summary = str(summary_resp)

        except Exception as e:
            print(f"智能摘要失败: {e}，回退到简单摘要")
            return self._generate_simple_summary(history)

        return f"""## 历史摘要（{len(to_compress)} 条消息）
{summary}

---
（已压缩，保留最近 {self.config.min_retain_rounds} 轮完整对话）"""

    def _format_history_for_summary(self, history: List[Message]) -> str:
        """把历史格式化成适合摘要的文本"""
        lines = []
        for msg in history:
            content = msg.content[:500] if len(msg.content) > 500 else msg.content
            lines.append(f"[{msg.role}]: {content}")
        return "\n\n".join(lines)

    def _get_summary_llm(self) -> HelloAgentsLLM:
        """获取摘要专用 LLM，惰性创建并缓存"""
        if not hasattr(self, "_summary_llm"):
            self._summary_llm = HelloAgentsLLM(
                provider=self.config.summary_llm_provider,
                model=self.config.summary_llm_model,
                temperature=self.config.summary_temperature,
                max_tokens=self.config.summary_max_tokens,
            )
        return self._summary_llm

    def _build_tool_schemas(self) -> List[Dict[str, Any]]:
        """构建用户工具的 Function Calling Schema"""
        if not self.tool_registry:
            return []

        schemas: List[Dict[str, Any]] = []

        for tool in self.tool_registry.get_all_tools():
            properties = {}
            required = []

            for param in tool.get_parameters():
                properties[param.name] = {
                    "type": self._map_parameter_type(param.type),
                    "description": param.description or "",
                }
                if param.default is not None:
                    properties[param.name]["default"] = param.default
                if getattr(param, "required", True):
                    required.append(param.name)

            schema = {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                    },
                },
            }
            if required:
                schema["function"]["parameters"]["required"] = required

            schemas.append(schema)

        for name, info in getattr(self.tool_registry, "_functions", {}).items():
            schemas.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": info.get("description", ""),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "input": {
                                "type": "string",
                                "description": "输入文本",
                            }
                        },
                        "required": ["input"],
                    },
                },
            })

        return schemas

    @staticmethod
    def _map_parameter_type(param_type: str) -> str:
        """把工具参数类型映射成 JSON Schema 类型"""
        normalized = (param_type or "").lower()
        if normalized in {
            "string",
            "number",
            "integer",
            "boolean",
            "array",
            "object",
        }:
            return normalized
        return "string"

    def _execute_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> str:
        """执行工具调用，返回字符串结果"""
        if not self.tool_registry:
            return "错误：未配置工具注册表"

        tool = self.tool_registry.get_tool(tool_name)
        if tool:
            try:
                response = tool.run_with_timing(arguments)

                if response.status == ToolStatus.ERROR:
                    code = (
                        response.error_info.get("code", "UNKNOWN")
                        if response.error_info
                        else "UNKNOWN"
                    )
                    return f"错误 [{code}]: {response.text}"

                if response.status == ToolStatus.PARTIAL:
                    text = f"部分成功: {response.text}"
                else:
                    text = response.text

                truncate_result = self.truncator.truncate(
                    tool_name=tool_name,
                    output=text,
                )
                return truncate_result["preview"]

            except Exception as exc:
                return f"工具调用失败: {exc}"

        get_function = getattr(self.tool_registry, "get_function", None)
        func = get_function(tool_name) if get_function else None
        if func:
            try:
                input_text = arguments.get("input", "")
                response = self.tool_registry.execute_tool(
                    tool_name,
                    input_text,
                )

                if response.status == ToolStatus.ERROR:
                    code = (
                        response.error_info.get("code", "UNKNOWN")
                        if response.error_info
                        else "UNKNOWN"
                    )
                    return f"错误 [{code}]: {response.text}"

                if response.status == ToolStatus.PARTIAL:
                    text = f"部分成功: {response.text}"
                else:
                    text = response.text

                truncate_result = self.truncator.truncate(
                    tool_name=tool_name,
                    output=text,
                )
                return truncate_result["preview"]

            except Exception as exc:
                return f"工具调用失败: {exc}"

        return f"错误：未找到工具 {tool_name}"

    def __str__(self) -> str:
        return f"Agent(name={self.name}, model={self.llm.model})"

    def __repr__(self) -> str:
        return self.__str__()



    def save_session(self, session_name="auto"):
        if not self.session_store:
            raise RuntimeError("会话持久化未启用，请设置 session_enabled=True")

        return self.session_store.save(
            agent_config=self._get_agent_config(),
            history=self.get_history(),
            tool_schema_hash=self._compute_tool_schema_hash(),
            read_cache=self._get_read_cache(),
            metadata=self._session_metadata,
            session_name=session_name,
        )

    def load_session(self, filepath, check_consistency=True):
        if not self.session_store:
            raise RuntimeError("会话持久化未启用，请设置 session_enabled=True")

        data = self.session_store.load(filepath)

        if check_consistency:
            config_check = self.session_store.check_config_consistency(
                data.get("agent_config", {}),
                self._get_agent_config(),
            )
            if not config_check["consistent"]:
                print("⚠️ 会话配置与当前 Agent 不一致：")
                for warning in config_check["warnings"]:
                    print(f"  - {warning}")

            tool_check = self.session_store.check_tool_schema_consistency(
                data.get("tool_schema_hash", ""),
                self._compute_tool_schema_hash(),
            )
            if tool_check["changed"]:
                print("⚠️ 工具 Schema 已变化：")
                print(f"  {tool_check['recommendation']}")

        self.history_manager.clear()
        for msg_data in data.get("history", []):
            self.history_manager.append(Message.from_dict(msg_data))

        self._history_token_count = self.token_counter.count_messages(
            self.get_history()
        )

        if self.tool_registry and hasattr(self.tool_registry, "read_metadata_cache"):
            self.tool_registry.read_metadata_cache = data.get("read_cache", {})

        if data.get("metadata"):
            self._session_metadata = data["metadata"]

        return filepath

    def list_sessions(self):
        if not self.session_store:
            return []
        return self.session_store.list_sessions()

    def _auto_save(self):
        if not self.session_store:
            return

        try:
            self.save_session("auto")
        except Exception as e:
            print(f"⚠️ 自动保存失败: {e}")

    def _get_agent_config(self):
        return {
            "name": self.name,
            "agent_type": self.__class__.__name__,
            "llm_provider": getattr(self.llm, "provider", ""),
            "llm_model": getattr(self.llm, "model", ""),
            "max_steps": getattr(self, "max_steps", None),
        }

    def _get_read_cache(self):
        if self.tool_registry and hasattr(self.tool_registry, "read_metadata_cache"):
            return self.tool_registry.read_metadata_cache
        return {}

    def _compute_tool_schema_hash(self):
        if not self.tool_registry:
            return ""

        schemas = self._build_tool_schemas()
        payload = json.dumps(
            schemas,
            sort_keys=True,
            ensure_ascii=False,
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def run_as_subagent(
        self,
        task: str,
        tool_filter: Optional['ToolFilter'] = None,
        return_summary: bool = True,
        max_steps_override: Optional[int] = None
    ) -> Dict[str, Any]:
        """作为子代理运行（上下文隔离模式）

        特性：
        - 上下文隔离：创建独立的历史记录，不污染主 Agent 上下文
        - 工具过滤：可选的工具访问控制
        - 摘要返回：返回结构化摘要而非完整历史
        - 状态恢复：执行后自动恢复原始状态

        Args:
            task: 子任务描述
            tool_filter: 工具过滤器（可选），用于限制可用工具
            return_summary: 是否返回摘要（True）或完整结果（False）
            max_steps_override: 覆盖最大步数（可选）

        Returns:
            {
                "success": bool,           # 是否成功完成
                "summary": str,            # 任务摘要（如果 return_summary=True）
                "result": str,             # 完整结果（如果 return_summary=False）
                "metadata": {              # 执行元数据
                    "steps": int,          # 执行步数
                    "tokens": int,         # 消耗 Token 数（估算）
                    "duration_seconds": float,  # 执行时长
                    "tools_used": List[str],    # 使用的工具列表
                    "error": Optional[str]      # 错误信息（如果失败）
                }
            }
        """
        from datetime import datetime
        import time

        # 1. 保存当前状态
        original_history = self.history_manager.get_history().copy()
        original_tools = None
        original_max_steps = None

        # 2. 创建隔离的新历史
        self.history_manager.clear()

        # 3. 应用工具过滤（如果提供）
        if tool_filter and self.tool_registry:
            original_tools = self._apply_tool_filter(tool_filter)

        # 4. 覆盖最大步数（如果提供）
        if max_steps_override is not None and hasattr(self, 'max_steps'):
            original_max_steps = self.max_steps
            self.max_steps = max_steps_override

        # 记录开始时间
        start_time = time.time()
        success = False
        result = ""
        error_msg = None

        try:
            # 5. 执行任务
            result = self.run(task)
            success = True

        except KeyboardInterrupt:
            error_msg = "用户中断"
            raise

        except Exception as e:
            error_msg = str(e)
            result = f"执行失败: {error_msg}"

        finally:
            # 记录执行时长
            duration = time.time() - start_time

            # 6. 收集元数据
            metadata = self._get_subagent_metadata(duration, error_msg)

            # 7. 生成摘要（如果需要）
            if return_summary:
                summary = self._generate_subagent_summary(task, result, metadata)

            # 8. 恢复原始状态
            self.history_manager.clear()
            for msg in original_history:
                self.history_manager.append(msg)

            if original_tools is not None:
                self._restore_tools(original_tools)

            if original_max_steps is not None:
                self.max_steps = original_max_steps

        # 9. 返回结果
        if return_summary:
            return {
                "success": success,
                "summary": summary,
                "metadata": metadata
            }
        else:
            return {
                "success": success,
                "result": result,
                "metadata": metadata
            }

    def _apply_tool_filter(self, tool_filter: 'ToolFilter') -> List[str]:
        """应用工具过滤器

        Args:
            tool_filter: 工具过滤器实例

        Returns:
            原始工具列表（用于恢复）
        """
        if not self.tool_registry:
            return []

        # 保存原始工具列表
        original_tools = self.tool_registry.list_tools()

        # 获取过滤后的工具列表
        filtered_tools = tool_filter.filter(original_tools)

        # 临时移除不允许的工具
        for tool_name in original_tools:
            if tool_name not in filtered_tools:
                self.tool_registry._temp_disabled_tools = getattr(
                    self.tool_registry, '_temp_disabled_tools', {}
                )
                tool = self.tool_registry.get_tool(tool_name)
                if tool:
                    self.tool_registry._temp_disabled_tools[tool_name] = tool
                    # 从注册表中临时移除
                    if tool_name in self.tool_registry._tools:
                        del self.tool_registry._tools[tool_name]

        return original_tools

    def _restore_tools(self, original_tools: List[str]):
        """恢复原始工具列表

        Args:
            original_tools: 原始工具名称列表
        """
        if not self.tool_registry:
            return

        # 恢复被禁用的工具
        if hasattr(self.tool_registry, '_temp_disabled_tools'):
            for tool_name, tool in self.tool_registry._temp_disabled_tools.items():
                self.tool_registry._tools[tool_name] = tool

            # 清空临时禁用列表
            self.tool_registry._temp_disabled_tools = {}

    def _get_subagent_metadata(self, duration: float, error: Optional[str]) -> Dict[str, Any]:
        """获取子代理执行元数据

        Args:
            duration: 执行时长（秒）
            error: 错误信息（可选）

        Returns:
            元数据字典
        """
        history = self.history_manager.get_history()

        # 估算步数（用户+助手消息对）
        steps = sum(1 for msg in history if msg.role == "assistant")

        # 估算 Token 数（简化：字符数 / 4）
        total_chars = sum(len(msg.content) for msg in history)
        tokens = total_chars // 4

        # 提取使用的工具
        tools_used = self._extract_tools_from_history(history)

        metadata = {
            "steps": steps,
            "tokens": tokens,
            "duration_seconds": round(duration, 2),
            "tools_used": tools_used
        }

        if error:
            metadata["error"] = error

        return metadata

    def _extract_tools_from_history(self, history: List[Message]) -> List[str]:
        """从历史中提取使用的工具

        Args:
            history: 历史消息列表

        Returns:
            工具名称列表（去重）
        """
        tools = set()

        for msg in history:
            # 检查 tool_calls（FunctionCallAgent）
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    if isinstance(tool_call, dict) and 'function' in tool_call:
                        tools.add(tool_call['function'].get('name', ''))

            # 检查内容中的工具调用（ReActAgent）
            if msg.role == "assistant" and "Action:" in msg.content:
                import re
                matches = re.findall(r'Action:\s*(\w+)\[', msg.content)
                tools.update(matches)

        return sorted(list(tools))

    def _generate_subagent_summary(
        self,
        task: str,
        result: str,
        metadata: Dict[str, Any]
    ) -> str:
        """生成子代理执行摘要

        Args:
            task: 任务描述
            result: 执行结果
            metadata: 执行元数据

        Returns:
            摘要文本
        """
        # 截断结果（避免摘要过长）
        max_result_len = 500
        if len(result) > max_result_len:
            result_preview = result[:max_result_len] + "..."
        else:
            result_preview = result

        # 构建摘要
        summary_parts = [
            f"任务: {task}",
            f"结果: {result_preview}",
            f"步数: {metadata['steps']}",
            f"耗时: {metadata['duration_seconds']}秒"
        ]

        if metadata.get('tools_used'):
            summary_parts.append(f"工具: {', '.join(metadata['tools_used'])}")

        if metadata.get('error'):
            summary_parts.append(f"错误: {metadata['error']}")

        return "\n".join(summary_parts)

    def _register_task_tool(self):
        """注册 TaskTool（子代理工具）

        自动注册逻辑，支持用户自定义工厂函数。
        """
        from ..tools.builtin.task_tool import TaskTool
        from ..agents.factory import default_subagent_factory

        # 创建子代理工厂函数
        def agent_factory(agent_type: str) -> Agent:
            """子代理工厂函数"""
            # 决定使用哪个 LLM
            if self.config.subagent_use_light_llm:
                # 使用轻量模型
                light_llm = self._create_light_llm()
            else:
                # 使用主模型
                light_llm = self.llm

            # 使用默认工厂创建子代理
            return default_subagent_factory(
                agent_type=agent_type,
                llm=light_llm,
                tool_registry=self.tool_registry,
                config=self.config
            )

        # 创建并注册 TaskTool
        task_tool = TaskTool(
            agent_factory=agent_factory,
            tool_registry=self.tool_registry,
            config=self.config
        )

        self.tool_registry.register_tool(task_tool)

    def _create_light_llm(self) -> HelloAgentsLLM:
        """创建轻量模型 LLM 实例"""
        light_llm = HelloAgentsLLM(
            provider=self.config.subagent_light_llm_provider,
            model=self.config.subagent_light_llm_model,
            temperature=self.llm.temperature
            if hasattr(self.llm, "temperature")
            else 0.7,
            max_tokens=self.llm.max_tokens
            if hasattr(self.llm, "max_tokens")
            else None,
        )
        return light_llm