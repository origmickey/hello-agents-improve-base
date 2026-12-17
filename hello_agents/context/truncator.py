import json
import os
from datetime import datetime
from typing import Any, Dict, Optional


class ObservationTruncator:
    def __init__(
        self,
        max_lines=2000,
        max_bytes=51200,
        truncate_direction="head",
        output_dir="tool-output",
    ):
        self.max_lines = max_lines
        self.max_bytes = max_bytes
        self.truncate_direction = truncate_direction
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def truncate(self, tool_name: str, output: str, metadata=None):
        lines = output.splitlines()
        size = len(output.encode("utf-8"))

        if len(lines) <= self.max_lines and size <= self.max_bytes:
            return {
                "truncated": False,
                "preview": output,
                "full_output_path": None,
                "stats": {
                    "original_lines": len(lines),
                    "original_bytes": size,
                },
            }

        if self.truncate_direction == "tail":
            kept = lines[-self.max_lines:]
        elif self.truncate_direction == "head_tail":
            half = self.max_lines // 2
            kept = lines[:half] + ["...(中间省略)..."] + lines[-half:]
        else:
            kept = lines[:self.max_lines]

        preview = "\n".join(kept)
        full_path = self._save_full_output(tool_name, output, metadata)

        return {
            "truncated": True,
            "preview": preview,
            "full_output_path": full_path,
            "stats": {
                "direction": self.truncate_direction,
                "original_lines": len(lines),
                "original_bytes": size,
                "kept_lines": len(kept),
            },
        }

    def _save_full_output(self, tool_name, output, metadata):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"tool_{timestamp}_{tool_name}.json"
        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "tool": tool_name,
                    "output": output,
                    "timestamp": datetime.now().isoformat(),
                    "metadata": metadata or {},
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        return filepath