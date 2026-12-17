from hello_agents.tools.base import Tool, ToolParameter
from hello_agents.tools.response import ToolResponse


class SkillTool(Tool):
    def __init__(self, skill_loader):
        super().__init__("use_skill", "按需加载并使用一个技能")
        self.skill_loader = skill_loader

    def get_parameters(self):
        return [
            ToolParameter(
                name="skill_name",
                type="string",
                description="要加载的技能名称",
                required=True,
            )
        ]

    def run(self, parameters):
        name = parameters.get("skill_name")
        skill = self.skill_loader.get_skill(name)
        if not skill:
            return ToolResponse.error(
                code="NOT_FOUND",
                message=f"未找到技能 {name}",
            )
        return ToolResponse.success(
            text=skill.body,
            data={"name": skill.name, "path": str(skill.path)},
        )