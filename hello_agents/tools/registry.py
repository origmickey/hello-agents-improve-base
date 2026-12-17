import json
import time
from typing import Any, Callable, Dict, Optional

from .base import Tool
from .response import ToolResponse, ToolStatus
from .errors import ToolErrorCode
from .circuit_breaker import CircuitBreaker


class ToolRegistry:
    def __init__(self, circuit_breaker=None):
        self._tools: dict[str, Tool] = {}
        self._functions: dict[str, dict[str, Any]] = {}
        self.circuit_breaker = circuit_breaker or CircuitBreaker()

    def register_tool(self, tool: Tool, auto_expand=True):
        if auto_expand and getattr(tool, "expandable", False):
            expanded = tool.get_expanded_tools()
            if expanded:
                for sub_tool in expanded:
                    self._tools[sub_tool.name] = sub_tool
                return

        self._tools[tool.name] = tool

    def register_function(self, func: Callable, name=None, description=None):
        name = name or func.__name__
        description = description or (func.__doc__ or f"执行 {name}").strip().splitlines()[0]
        self._functions[name] = {
            "description": description,
            "func": func,
        }

    def get_tool(self, name):
        return self._tools.get(name)

    def list_tools(self):
        return list(self._tools.keys()) + list(self._functions.keys())

    def get_all_tools(self):
        return list(self._tools.values())

    def get_all_tool_schemas(self):
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute_tool(self, name, input_text):
        if self.circuit_breaker.is_open(name):
            return ToolResponse.error(
                code=ToolErrorCode.CIRCUIT_OPEN,
                message=f"工具 {name} 当前被禁用",
            )

        if name in self._tools:
            tool = self._tools[name]
            if isinstance(input_text, str):
                try:
                    parameters = json.loads(input_text)
                except json.JSONDecodeError:
                    parameters = {"input": input_text}
            elif isinstance(input_text, dict):
                parameters = input_text
            else:
                parameters = {"input": str(input_text)}

            response = tool.run_with_timing(parameters)
            self.circuit_breaker.record_result(name, response)
            return response

        if name in self._functions:
            func = self._functions[name]["func"]
            start = time.time()
            try:
                result = func(input_text)
                response = ToolResponse.success(
                    text=str(result),
                    data={"output": result},
                    stats={"time_ms": int((time.time() - start) * 1000)},
                )
            except Exception as e:
                response = ToolResponse.error(
                    code=ToolErrorCode.EXECUTION_ERROR,
                    message=str(e),
                    stats={"time_ms": int((time.time() - start) * 1000)},
                )
            self.circuit_breaker.record_result(name, response)
            return response

        return ToolResponse.error(
            code=ToolErrorCode.NOT_FOUND,
            message=f"未找到工具 {name}",
        )


global_registry = ToolRegistry()