from dataclasses import dataclass, field
from pathlib import Path
from typing import List


from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    body: str = ""
    scripts: List[Path] = field(default_factory=list)
    examples: List[Path] = field(default_factory=list)
    references: List[Path] = field(default_factory=list)




class SkillLoader:
    def __init__(self, skills_dir: Path):
        self.skills_dir = Path(skills_dir)
        self._skills: Dict[str, Skill] = {}
        self._scan_skills()

    def _scan_skills(self):
        if not self.skills_dir.exists():
            return

        for path in self.skills_dir.glob("*/SKILL.md"):
            metadata = self._parse_frontmatter_only(path)
            if not metadata:
                continue

            name = metadata.get("name") or path.parent.name
            description = metadata.get("description", "")

            self._skills[name] = Skill(
                name=name,
                description=description,
                path=path.parent,
                body="",
            )

    def _parse_frontmatter_only(self, path: Path) -> Optional[Dict]:
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            return {}

        parts = text.split("---", 2)
        if len(parts) < 3:
            return {}

        metadata = {}
        for line in parts[1].splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                metadata[key.strip()] = value.strip()
        return metadata

    def get_descriptions(self):
        return "\n".join(
            f"- {skill.name}: {skill.description}"
            for skill in self._skills.values()
        )

    def get_skill(self, name):
        skill = self._skills.get(name)
        if not skill:
            return None

        if not skill.body:
            text = skill.path.joinpath("SKILL.md").read_text(encoding="utf-8")
            skill.body = text

        return skill

    def list_skills(self):
        return list(self._skills.keys())