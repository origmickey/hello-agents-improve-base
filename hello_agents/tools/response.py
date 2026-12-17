# hello_agents/tools/response.py
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
"""工具响应协议"""

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class ToolStatus(Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    ERROR = "error"


@dataclass
class ToolResponse:
    status: ToolStatus
    text: str
    data: Dict[str, Any] = field(default_factory=dict)
    error_info: Optional[Dict[str, str]] = None
    stats: Optional[Dict[str, Any]] = None
    context: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "status": self.status.value,
            "text": self.text,
            "data": self.data,
        }
        if self.error_info:
            result["error"] = self.error_info
        if self.stats:
            result["stats"] = self.stats
        if self.context:
            result["context"] = self.context
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolResponse":
        return cls(
            status=ToolStatus(data.get("status", "success")),
            text=data.get("text", ""),
            data=data.get("data", {}),
            error_info=data.get("error"),
            stats=data.get("stats"),
            context=data.get("context"),
        )

    @classmethod
    def from_json(cls, json_str: str) -> "ToolResponse":
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def success(cls, text, data=None, stats=None, context=None):
        return cls(
            status=ToolStatus.SUCCESS,
            text=text,
            data=data or {},
            stats=stats,
            context=context,
        )

    @classmethod
    def partial(cls, text, data=None, stats=None, context=None):
        return cls(
            status=ToolStatus.PARTIAL,
            text=text,
            data=data or {},
            stats=stats,
            context=context,
        )

    @classmethod
    def error(cls, code, message, stats=None, context=None):
        return cls(
            status=ToolStatus.ERROR,
            text=message,
            data={},
            error_info={"code": code, "message": message},
            stats=stats,
            context=context,
        )