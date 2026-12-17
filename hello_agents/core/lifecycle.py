from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, Optional
import time


class EventType(Enum):
    AGENT_START = "agent_start"
    AGENT_FINISH = "agent_finish"
    AGENT_ERROR = "agent_error"

    STEP_START = "step_start"
    STEP_FINISH = "step_finish"

    LLM_START = "llm_start"
    LLM_CHUNK = "llm_chunk"
    LLM_FINISH = "llm_finish"

    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    TOOL_ERROR = "tool_error"

    THINKING = "thinking"
    REFLECTION = "reflection"
    PLAN = "plan"


@dataclass
class AgentEvent:
    type: EventType
    timestamp: float
    agent_name: str
    data: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, event_type, agent_name, **data):
        return cls(
            type=event_type,
            timestamp=time.time(),
            agent_name=agent_name,
            data=data,
        )

    def to_dict(self):
        return {
            "type": self.type.value,
            "timestamp": self.timestamp,
            "agent_name": self.agent_name,
            "data": self.data,
        }


LifecycleHook = Optional[Callable[[AgentEvent], Awaitable[None]]]


@dataclass
class ExecutionContext:
    input_text: str
    current_step: int = 0
    total_tokens: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def increment_step(self):
        self.current_step += 1

    def add_tokens(self, tokens: int):
        self.total_tokens += tokens