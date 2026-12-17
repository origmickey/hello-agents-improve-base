from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

@dataclass
class LLMResponse:
    """统一的 LLM 响应对象"""

    content: str
    model: str
    usage: Dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    reasoning_content: Optional[str] = None

    def __str__(self) -> str:
        return self.content

    def to_dict(self) -> Dict:
        result = {
            "content": self.content,
            "model": self.model,
            "usage": self.usage,
            "latency_ms": self.latency_ms,
        }
        if self.reasoning_content:
            result["reasoning_content"] = self.reasoning_content
        return result


@dataclass
class StreamStats:
    """流式调用结束后的统计信息"""

    model: str
    usage: Dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    reasoning_content: Optional[str] = None

    def to_dict(self) -> Dict:
        result = {
            "model": self.model,
            "usage": self.usage,
            "latency_ms": self.latency_ms,
        }
        if self.reasoning_content:
            result["reasoning_content"] = self.reasoning_content
        return result

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str

@dataclass
class LLMToolResponse:
    content: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    model: str = ''
    usage: Dict[str, Any] = field(default_factory=dict)
    latency_ms: int = 0