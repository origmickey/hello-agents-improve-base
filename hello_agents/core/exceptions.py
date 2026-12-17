"""HelloAgents 异常体系"""


class HelloAgentsException(Exception):
    """所有 HelloAgents 异常的基类"""


class LLMException(HelloAgentsException):
    """LLM 调用相关异常"""


class AgentException(HelloAgentsException):
    """Agent 运行相关异常"""


class ConfigException(HelloAgentsException):
    """配置相关异常"""


class ToolException(HelloAgentsException):
    """工具相关异常"""