import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class TraceLogger:
    def __init__(
        self,
        output_dir="memory/traces",
        sanitize=True,
        html_include_raw_response=False,
    ):
        self.output_dir = Path(output_dir)
        self.sanitize = sanitize
        self.html_include_raw = html_include_raw_response

        self.session_id = self._generate_session_id()
        self._events: List[Dict] = []

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.jsonl_path = self.output_dir / f"trace-{self.session_id}.jsonl"
        self.html_path = self.output_dir / f"trace-{self.session_id}.html"

        self.jsonl_file = open(self.jsonl_path, "w", encoding="utf-8")
        self.html_file = open(self.html_path, "w", encoding="utf-8")

        self._write_html_header()

    def _generate_session_id(self):
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"s-{timestamp}-{uuid.uuid4().hex[:4]}"

    def log_event(self, event: str, payload: Dict[str, Any], step: Optional[int] = None):
        event_obj = {
            "ts": datetime.now().isoformat(),
            "session_id": self.session_id,
            "step": step,
            "event": event,
            "payload": payload,
        }

        if self.sanitize:
            event_obj = self._sanitize_event(event_obj)

        self._events.append(event_obj)
        self.jsonl_file.write(json.dumps(event_obj, ensure_ascii=False) + "\n")
        self.jsonl_file.flush()

        self._write_html_event(event_obj)

    def _sanitize_event(self, event):
        event = dict(event)
        event["payload"] = self._sanitize_value(event.get("payload", {}))
        return event

    def _sanitize_value(self, value):
        if isinstance(value, str):
            value = re.sub(r"sk-[a-zA-Z0-9]+", "sk-***", value)
            value = re.sub(r"Bearer\s+[a-zA-Z0-9_\-]+", "Bearer ***", value)
            value = re.sub(r"(/Users/|/home/|C:\\Users\\)[^/\\]+", r"\1***", value)
            return value
        if isinstance(value, dict):
            return {k: self._sanitize_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._sanitize_value(v) for v in value]
        return value

    def finalize(self):
        stats = self._compute_stats()
        self._write_html_footer(stats)
        self.jsonl_file.close()
        self.html_file.close()

    def _write_html_header(self):
        self.html_file.write(
            "<html><head><meta charset='utf-8'><title>Agent Trace</title></head><body>"
        )
        self.html_file.write("<h1>Agent Trace</h1><div id='events'>")

    def _write_html_event(self, event):
        self.html_file.write(
            f"<div class='event'>"
            f"<h3>{event['event']}</h3>"
            f"<pre>{json.dumps(event['payload'], ensure_ascii=False, indent=2)}</pre>"
            f"</div>"
        )
        self.html_file.flush()

    def _write_html_footer(self, stats):
        self.html_file.write("</div>")
        self.html_file.write(
            f"<h2>统计</h2><pre>{json.dumps(stats, ensure_ascii=False, indent=2)}</pre>"
        )
        self.html_file.write("</body></html>")

    def _compute_stats(self):
        stats = {
            "total_steps": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "tool_calls": {},
            "errors": [],
            "duration_seconds": 0.0,
            "model_calls": 0,
        }

        session_start = None
        session_end = None

        for event in self._events:
            if event["event"] == "session_start":
                session_start = datetime.fromisoformat(event["ts"])

            if event["event"] == "session_end":
                session_end = datetime.fromisoformat(event["ts"])

            if event.get("step"):
                stats["total_steps"] = max(stats["total_steps"], event["step"])

            if event["event"] == "model_output":
                usage = event.get("payload", {}).get("usage", {})
                stats["total_tokens"] += usage.get("total_tokens", 0)
                stats["total_cost"] += usage.get("cost", 0.0)
                stats["model_calls"] += 1

            if event["event"] == "tool_call":
                tool_name = event["payload"].get("tool_name", "unknown")
                stats["tool_calls"][tool_name] = (
                        stats["tool_calls"].get(tool_name, 0) + 1
                )

            if event["event"] == "error":
                stats["errors"].append({
                    "step": event.get("step"),
                    "type": event["payload"].get("error_type"),
                    "message": event["payload"].get("message"),
                })

        if session_start and session_end:
            stats["duration_seconds"] = (
                    session_end - session_start
            ).total_seconds()

        return stats