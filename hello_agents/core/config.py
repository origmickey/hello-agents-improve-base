"""配置管理"""

import os
from typing import Any, Dict, Optional

from pydantic import BaseModel


class Config(BaseModel):
    """HelloAgents 配置类"""

    # LLM 配置
    default_model: str = "gpt-3.5-turbo"
    default_provider: str = "openai"
    temperature: float = 0.7
    max_tokens: Optional[int] = None

    # 系统配置
    debug: bool = False
    log_level: str = "INFO"

    # 历史
    max_history_length: int = 100

    # 上下文
    context_window: int = 128000
    compression_threshold: float = 0.8
    min_retain_rounds: int = 10
    enable_smart_compression: bool = False

    # 摘要
    summary_llm_provider: str = "deepseek"
    summary_llm_model: str = "deepseek-chat"
    summary_max_tokens: int = 800
    summary_temperature: float = 0.3

    # 工具输出
    tool_output_max_lines: int = 2000
    tool_output_max_bytes: int = 51200
    tool_output_dir: str = "tool-output"
    tool_output_truncate_direction: str = "head"

    # Trace
    trace_enabled: bool = False
    trace_dir: str = "memory/traces"
    trace_sanitize: bool = True
    trace_html_include_raw_response: bool = False

    # Skills
    skills_enabled: bool = False
    skills_dir: str = "skills"
    skills_auto_register: bool = True

    # 熔断
    circuit_enabled: bool = True
    circuit_failure_threshold: int = 3
    circuit_recovery_timeout: int = 300

    # Session
    session_enabled: bool = False
    session_dir: str = "memory/sessions"
    auto_save_enabled: bool = False
    auto_save_interval: int = 10

    # 子代理
    subagent_enabled: bool = False
    subagent_max_steps: int = 15
    subagent_use_light_llm: bool = False
    subagent_light_llm_provider: str = "deepseek"
    subagent_light_llm_model: str = "deepseek-chat"

    # TodoWrite
    todowrite_enabled: bool = False
    todowrite_persistence_dir: str = "memory/todos"

    # DevLog
    devlog_enabled: bool = False
    devlog_persistence_dir: str = "memory/devlogs"

    # 异步
    async_enabled: bool = True
    max_concurrent_tools: int = 3
    hook_timeout_seconds: float = 5.0
    llm_async_timeout: int = 120
    tool_async_timeout: int = 30

    # 流式
    stream_enabled: bool = True
    stream_buffer_size: int = 100
    stream_include_thinking: bool = True
    stream_include_tool_calls: bool = True

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            temperature=float(os.getenv("TEMPERATURE", "0.7")),
            max_tokens=int(os.getenv("MAX_TOKENS")) if os.getenv("MAX_TOKENS") else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()