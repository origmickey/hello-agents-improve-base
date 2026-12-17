

from datetime import datetime
from typing import Any, Dict, List

from ..core.message import Message


class HistoryManager:
    def __init__(self, min_retain_rounds=10, compression_threshold=0.8):
        self._history: List[Message] = []
        self.min_retain_rounds = min_retain_rounds
        self.compression_threshold = compression_threshold

    def append(self, message: Message):
        self._history.append(message)

    def get_history(self):
        return self._history.copy()

    def clear(self):
        self._history.clear()

    def estimate_rounds(self):
        rounds = 0
        i = 0
        while i < len(self._history):
            if self._history[i].role == "user":
                rounds += 1
                i += 1
                while i < len(self._history) and self._history[i].role != "user":
                    i += 1
            else:
                i += 1
        return rounds

    def find_round_boundaries(self):
        return [
            i for i, msg in enumerate(self._history)
            if msg.role == "user"
        ]

    def compress(self, summary: str):
        if self.estimate_rounds() <= self.min_retain_rounds:
            return

        boundaries = self.find_round_boundaries()
        if len(boundaries) <= self.min_retain_rounds:
            return

        keep_from = boundaries[-self.min_retain_rounds]
        summary_msg = Message(
            content=f"## Archived Session Summary\n{summary}",
            role="summary",
            metadata={"compressed_at": datetime.now().isoformat()},
        )
        self._history = [summary_msg] + self._history[keep_from:]

    def to_dict(self):
        return {
            "history": [msg.to_dict() for msg in self._history],
            "created_at": datetime.now().isoformat(),
            "rounds": self.estimate_rounds(),
        }

    def load_from_dict(self, data):
        self._history = [
            Message.from_dict(item)
            for item in data.get("history", [])
        ]