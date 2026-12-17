"""SessionStore - 会话持久化存储"""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class SessionStore:
    """会话存储器"""

    def __init__(self, session_dir: str = "memory/sessions"):
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)

    def _generate_session_id(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        unique_suffix = uuid.uuid4().hex[:8]
        return f"s-{timestamp}-{unique_suffix}"

    def save(
        self,
        agent_config: Dict[str, Any],
        history: List[Any],
        tool_schema_hash: str,
        read_cache: Dict[str, Dict],
        metadata: Dict[str, Any],
        session_name: Optional[str] = None,
    ) -> str:
        session_id = self._generate_session_id()

        if session_name:
            filename = f"{session_name}.json"
        else:
            filename = f"session-{session_id}.json"

        filepath = self.session_dir / filename

        session_data = {
            "session_id": session_id,
            "created_at": metadata.get(
                "created_at",
                datetime.now().isoformat(),
            ),
            "saved_at": datetime.now().isoformat(),
            "agent_config": agent_config,
            "history": [
                msg.to_dict() if hasattr(msg, "to_dict") else msg
                for msg in history
            ],
            "tool_schema_hash": tool_schema_hash,
            "read_cache": read_cache,
            "metadata": metadata,
        }

        temp_path = str(filepath) + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(
                session_data,
                f,
                indent=2,
                ensure_ascii=False,
            )

        os.replace(temp_path, filepath)

        return str(filepath)

    def load(self, filepath: str) -> Dict[str, Any]:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_sessions(self) -> List[Dict[str, Any]]:
        sessions = []

        for filepath in self.session_dir.glob("*.json"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)

                sessions.append({
                    "filename": filepath.name,
                    "filepath": str(filepath),
                    "session_id": data.get("session_id"),
                    "created_at": data.get("created_at"),
                    "saved_at": data.get("saved_at"),
                    "metadata": data.get("metadata", {}),
                })
            except Exception as e:
                print(f"⚠️ 警告：无法读取 {filepath}: {e}")

        sessions.sort(
            key=lambda x: x.get("saved_at", ""),
            reverse=True,
        )
        return sessions

    def delete(self, session_name: str) -> bool:
        filepath = self.session_dir / f"{session_name}.json"
        if filepath.exists():
            os.remove(filepath)
            return True
        return False

    def check_config_consistency(
        self,
        saved_config: Dict[str, Any],
        current_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        warnings = []

        if saved_config.get("llm_provider") != current_config.get("llm_provider"):
            warnings.append(
                f"LLM 提供商变化: "
                f"{saved_config.get('llm_provider')} → "
                f"{current_config.get('llm_provider')}"
            )

        if saved_config.get("llm_model") != current_config.get("llm_model"):
            warnings.append(
                f"模型变化: "
                f"{saved_config.get('llm_model')} → "
                f"{current_config.get('llm_model')}"
            )

        if saved_config.get("max_steps") != current_config.get("max_steps"):
            warnings.append(
                f"最大步数变化: "
                f"{saved_config.get('max_steps')} → "
                f"{current_config.get('max_steps')}"
            )

        return {
            "consistent": len(warnings) == 0,
            "warnings": warnings,
        }

    def check_tool_schema_consistency(
        self,
        saved_hash: str,
        current_hash: str,
    ) -> Dict[str, Any]:
        changed = saved_hash != current_hash

        return {
            "changed": changed,
            "saved_hash": saved_hash,
            "current_hash": current_hash,
            "recommendation": (
                "建议重新读取文件"
                if changed
                else "可以安全恢复"
            ),
        }